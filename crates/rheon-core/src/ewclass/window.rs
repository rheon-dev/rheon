//! `ew_class`'s window: every class's moments as sums of the window's own
//! rows ([`crate::Stacks`]), pooled class by class
//! ([`crate::ewcov::pool`]). A row is of one class, so a row alone is that
//! class's moments and its name.

use super::*;
use crate::ewcov::diag::pool::pool_diag_words;
use crate::ewcov::pool::{entry_bytes, no_weight, pool_moment_words};
use crate::window::{Aggregate, Closed, Live, Offer, Pack, Packer, Stacks};
use crate::{DiagMoments, Moments};

/// The window's clock and the sums of its older rows; the model's own are of
/// its newest alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Windowed {
    pub(super) clock: f64,
    pub(super) snaps: Stacks<ClassMoments>,
    /// Read from a state saved before the window's sums were its own, whose
    /// snapshots did not keep each class's first row's weight
    /// ([`crate::window::FirstRows`]), until [`EwClass::convert_window`] has.
    /// `None` in a state older still, whose prior is one unit row's at the
    /// window's start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) firsts: Option<Vec<crate::window::FirstRows>>,
}

/// Every class's moments over some of a window's rows: in `classes` under
/// `full` and `tied`, in `diag_classes` under `diagonal`, as the model keeps
/// them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct ClassMoments {
    pub(super) n_eff: f64,
    pub(super) classes: Vec<Moments>,
    /// Empty in a snapshot saved before schema 66, whose diagonal classes
    /// were whole in `classes` (`EwClass::restore`).
    #[serde(default)]
    pub(super) diag_classes: Vec<DiagMoments>,
    /// In a row alone, whose moments are then the one class held: which.
    /// `None`, and not written, in sums.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) of: Option<RowClass>,
}

/// The class a row alone is of, among how many: past the last where its
/// label named none.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) struct RowClass {
    pub(super) class: u64,
    pub(super) classes: u64,
}

crate::pack_fields!(RowClass { class, classes });
crate::pack_fields!(ClassMoments {
    n_eff,
    classes,
    diag_classes,
    of
});

/// The bytes a budget counts of one entry of a window over `n` classes of `k`
/// slots: the shared weight, and each class's sums. A row alone is counted
/// as the sums it becomes.
fn class_bytes(n: usize, k: usize, diagonal: bool) -> usize {
    let class = if diagonal {
        (4 + 3 * k) * std::mem::size_of::<f64>()
    } else {
        entry_bytes(k, true)
    };
    std::mem::size_of::<f64>() + n * class
}

impl crate::Footprint for ClassMoments {
    fn footprint(&self) -> usize {
        if let Some(of) = self.of {
            let n = of.classes as usize;
            return match (self.classes.first(), self.diag_classes.first()) {
                (Some(m), _) => class_bytes(n, m.m.len(), false),
                (_, Some(m)) => class_bytes(n, m.m.len(), true),
                _ => 0,
            };
        }
        let full = self.classes.iter().map(crate::Footprint::footprint);
        let diag = self.diag_classes.iter().map(crate::Footprint::footprint);
        std::mem::size_of::<f64>() + full.sum::<usize>() + diag.sum::<usize>()
    }
}

impl ClassMoments {
    /// The sums of `classes` and `diag`, `lam` the decay still to be taken
    /// and `n_eff` the shared weight with it taken.
    fn held(n_eff: f64, classes: &[EwCov], diag: &[EwCovDiag], lam: f64) -> Self {
        Self {
            n_eff,
            classes: classes.iter().map(|c| Moments::held(c, lam)).collect(),
            diag_classes: diag.iter().map(|c| DiagMoments::held(c, lam)).collect(),
            of: None,
        }
    }

    /// Whether this is an entry of a window over `n` classes of `k` slots, a
    /// row alone only where `row` says one may stand.
    pub(super) fn fits(&self, n: usize, k: usize, diagonal: bool, row: bool) -> bool {
        let (full, diag) = (self.classes.as_slice(), self.diag_classes.as_slice());
        let held = if self.of.is_some() { 1 } else { n };
        let counts = if diagonal { (0, held) } else { (held, 0) };
        (full.len(), diag.len()) == counts
            && self.n_eff.is_finite()
            && self.n_eff >= 0.0
            && full.iter().all(|m| m.fits(k, self.of.is_some(), true))
            && diag.iter().all(|m| m.fits(k, self.of.is_some(), true))
            && self
                .of
                .is_none_or(|of| row && of.classes as usize == n && of.class <= of.classes)
    }

    /// The labelled rows' weight, the sum of its squares and their count,
    /// every class's together. A class with no sum of squares kept reads its
    /// weight as a count of rows.
    fn labelled(&self) -> (f64, f64, u64) {
        let full = self.classes.iter().map(|m| (m.w, m.q, m.rows));
        let diag = self.diag_classes.iter().map(|m| (m.w, m.q, m.rows));
        full.chain(diag).fold((0.0, 0.0, 0), |(w, q, n), m| {
            (w + m.0, q + m.1.unwrap_or(m.0), n + m.2.unwrap_or(0))
        })
    }

    /// How many of these rows are of class `c`.
    fn rows_of(&self, c: usize) -> Option<u64> {
        let at = match self.of {
            Some(of) if of.class as usize != c => return Some(0),
            Some(_) => 0,
            None => c,
        };
        let full = self.classes.get(at).map(|m| m.rows);
        full.or_else(|| self.diag_classes.get(at).map(|m| m.rows))?
    }

    /// A row alone written out as the sums it is, for rows to be added to.
    fn fill(&mut self) {
        if self.of.is_some() {
            let row = std::mem::replace(self, self.emptied());
            self.pool_in(&row, &[1.0], true);
        }
    }
}

impl Aggregate for ClassMoments {
    fn pool_in(&mut self, other: &Self, f: &[f64], older: bool) {
        self.fill();
        self.n_eff += f.first().copied().unwrap_or(1.0) * other.n_eff;
        let at = other.of.map_or(0, |of| of.class as usize);
        for (own, theirs) in self.classes.iter_mut().skip(at).zip(&other.classes) {
            own.pool_in(theirs, f, older);
        }
        let f = f.first().copied().unwrap_or(1.0);
        for (own, theirs) in (self.diag_classes.iter_mut().skip(at)).zip(&other.diag_classes) {
            own.pool_in(theirs, f, older);
        }
    }

    fn emptied(&self) -> Self {
        let n = self.of.map(|of| of.classes as usize);
        let full = self.classes.iter().map(Moments::emptied);
        let diag = (self.diag_classes.iter()).map(|m| DiagMoments::none(m.m.len(), m.prior));
        let (mut classes, mut diag_classes): (Vec<_>, Vec<_>) = (full.collect(), diag.collect());
        if let Some(n) = n {
            // One class stands for each.
            classes = classes.first().map_or(Vec::new(), |m| vec![m.clone(); n]);
            diag_classes = (diag_classes.first()).map_or(Vec::new(), |m| vec![m.clone(); n]);
        }
        Self {
            n_eff: 0.0,
            classes,
            diag_classes,
            of: None,
        }
    }

    fn pool_words(
        out: &mut [f64],
        (newer, of): (&[f64], &[usize]),
        (block, its): (&[f64], &[usize]),
        f: &[f64],
    ) -> bool {
        let Some(shape) = Shape::of(of) else {
            return false;
        };
        let row = shape.is_row(its);
        if !row && its != of {
            return false;
        }
        let f = f.first().copied().unwrap_or(1.0);
        let pool = if shape.diagonal {
            pool_diag_words
        } else {
            pool_moment_words
        };
        let n = shape.words();
        if row {
            // Its class's words among the newer's, the rest as they are.
            out.copy_from_slice(newer);
            out[0] = newer[0] + f * block[0];
            let theirs = &block[1..block.len() - 2];
            let class = block[block.len() - 2].to_bits() as usize;
            if class < shape.classes {
                let at = 1 + class * n..1 + (class + 1) * n;
                let own = &newer[at.clone()];
                pool(&mut out[at], own, theirs, (shape.k, true, true), f);
            }
            return true;
        }
        out[0] = newer[0] + f * block[0];
        let (own, theirs) = (newer[1..].chunks_exact(n), block[1..].chunks_exact(n));
        for ((out, own), theirs) in out[1..].chunks_exact_mut(n).zip(own).zip(theirs) {
            pool(out, own, theirs, (shape.k, false, true), f);
        }
        true
    }
}

/// What the dimensions of a [`ClassMoments`]' sums say.
struct Shape {
    classes: usize,
    k: usize,
    diagonal: bool,
}

impl Shape {
    /// The dimensions each class writes: a [`Moments`]' or a
    /// [`DiagMoments`]', its row count, its squares and its prior's share
    /// there and no low part.
    fn class(&self) -> ([usize; 8], usize) {
        let k = self.k;
        if self.diagonal {
            ([k, k, k, 1, 1, 0, 1, 0], 7)
        } else {
            ([k, k, 0, k, 1, 1, 0, 1], 8)
        }
    }

    /// The numbers each class writes.
    fn words(&self) -> usize {
        let held = if self.diagonal {
            self.k
        } else {
            crate::ewcov::row_at(self.k)
        };
        4 + 2 * self.k + held
    }

    /// `None` where `dims` is of no such sums, or of a row alone.
    fn of(dims: &[usize]) -> Option<Self> {
        let [full, rest @ ..] = dims else {
            return None;
        };
        let (diagonal, classes, at) = match (full, rest) {
            (0, [n, rest @ ..]) => (true, *n, rest),
            _ => (false, *full, rest),
        };
        let shape = Self {
            classes,
            k: *at.first()?,
            diagonal,
        };
        let (class, n) = shape.class();
        let held = at.get(..classes * n)?;
        let tail: &[usize] = if diagonal { &[0] } else { &[0, 0] };
        (classes > 0
            && shape.k > 0
            && held.chunks_exact(n).all(|c| c == &class[..n])
            && at[classes * n..] == *tail)
            .then_some(shape)
    }

    /// Whether `dims` is of a row alone of such sums' shape.
    fn is_row(&self, dims: &[usize]) -> bool {
        let k = self.k;
        if self.diagonal {
            dims == [0, 1, k, 0, 0, 1, 1, 0, 1, 1]
        } else {
            dims == [1, k, 0, 0, 0, 1, 1, 0, 1, 0, 1]
        }
    }
}

/// One learned row as a window's block: `x` as its class learns it.
#[derive(Clone, Copy)]
struct RowOf<'a> {
    x: &'a [f64],
    label: Option<usize>,
    w: f64,
    classes: usize,
    diagonal: bool,
}

impl Offer<ClassMoments> for RowOf<'_> {
    fn bytes(&self) -> usize {
        class_bytes(self.classes, self.x.len(), self.diagonal)
    }

    fn write(&self, out: &mut Packer) {
        // `ClassMoments`' fields in their order, the one class a row's.
        let own = crate::ewcov::pool::RowOf {
            x: self.x,
            w: self.label.map_or(0.0, |_| self.w),
            prior: true,
        };
        self.w.pack(out);
        out.dim(usize::from(!self.diagonal));
        if !self.diagonal {
            own.write(out);
        }
        out.dim(usize::from(self.diagonal));
        if self.diagonal {
            own.write_diag(out);
        }
        Some(self.of()).pack(out);
    }

    fn into_snapshot(self) -> ClassMoments {
        let own = crate::ewcov::pool::RowOf {
            x: self.x,
            w: self.label.map_or(0.0, |_| self.w),
            prior: true,
        };
        let (mut classes, mut diag_classes) = (Vec::new(), Vec::new());
        if self.diagonal {
            diag_classes.push(own.diag());
        } else {
            classes.push(own.into_snapshot());
        }
        ClassMoments {
            n_eff: self.w,
            classes,
            diag_classes,
            of: Some(self.of()),
        }
    }
}

impl RowOf<'_> {
    fn of(&self) -> RowClass {
        RowClass {
            class: self.label.unwrap_or(self.classes) as u64,
            classes: self.classes as u64,
        }
    }
}

/// The model's own sums, of the window's newest rows, and the row about to
/// be learned.
pub(super) struct LiveOf<'a> {
    n_eff: &'a mut f64,
    classes: &'a mut [EwCov],
    diag: &'a mut [EwCovDiag],
    x: &'a [f64],
    label: Option<usize>,
    w: f64,
    lam: f64,
}

impl Live<ClassMoments> for LiveOf<'_> {
    fn row(&self) -> impl Offer<ClassMoments> + '_ {
        let full = self.classes.first().map(EwCov::means);
        let means = full.or_else(|| self.diag.first().map(EwCovDiag::means));
        RowOf {
            // A row no class learns has no weight, and is written as zeros of
            // a class's width.
            x: match self.label {
                Some(_) => self.x,
                None => means.unwrap_or(self.x),
            },
            label: self.label,
            w: self.w,
            classes: self.classes.len().max(self.diag.len()),
            diagonal: self.classes.is_empty(),
        }
    }

    fn sums(&self) -> ClassMoments {
        ClassMoments::held(*self.n_eff * self.lam, self.classes, self.diag, self.lam)
    }

    fn sums_into(&self, out: &mut ClassMoments) {
        // The covariances are where the room is.
        out.n_eff = *self.n_eff * self.lam;
        out.classes.truncate(self.classes.len());
        for (i, c) in self.classes.iter().enumerate() {
            match out.classes.get_mut(i) {
                Some(out) => out.set_held(c, self.lam),
                None => out.classes.push(Moments::held(c, self.lam)),
            }
        }
        out.diag_classes.clear();
        out.diag_classes
            .extend(self.diag.iter().map(|c| DiagMoments::held(c, self.lam)));
        out.of = None;
    }

    fn clear(&mut self) {
        *self.n_eff = 0.0;
        self.classes.iter_mut().for_each(EwCov::clear_rows);
        self.diag.iter_mut().for_each(EwCovDiag::clear_rows);
    }
}

/// The accumulators a row is scored on under a `window`: each class's own
/// pooled with the sums the window keeps of its older rows. One of the two is
/// empty, as in the model. Kept between rows in the step's buffers
/// ([`ScoreWork`]) and written over. Scratch, not state
/// ([`crate::window::Kept`]).
#[derive(Default)]
pub(super) struct View {
    pub(super) classes: Vec<EwCov>,
    pub(super) diag: Vec<EwCovDiag>,
    closed: Closed<ClassMoments>,
}

impl EwClass {
    /// The window, and the model's side of a learned row beside it: `x` as
    /// the class `label` learns it, of weight `w`, `lam` its step's decay.
    pub(super) fn beside<'a>(
        &'a mut self,
        x: &'a [f64],
        label: Option<usize>,
        (lam, w): (f64, f64),
    ) -> (Option<&'a mut Windowed>, LiveOf<'a>) {
        let live = LiveOf {
            n_eff: &mut self.n_eff,
            classes: &mut self.classes,
            diag: &mut self.diag_classes,
            x,
            label,
            w,
            lam,
        };
        (self.win.as_mut(), live)
    }

    /// The model's own sums back to those of no row.
    pub(super) fn clear_rows(&mut self) {
        self.beside(&[], None, (1.0, 0.0)).1.clear();
    }

    /// The bytes the budget counts of the window's next block.
    pub(super) fn next_bytes(&self) -> usize {
        let diagonal = self.classes.is_empty();
        class_bytes(self.cfg.n_classes, self.class_width(), diagonal)
    }

    /// The learned row given to the window, before the model's own sums take
    /// it: what is left of its weight for them, 0 where the window keeps it
    /// among its older rows; and whether its class's then begin with it,
    /// those they hold being of later rows.
    #[inline(always)]
    pub(super) fn window_row(
        &mut self,
        x: &[f64],
        label: Option<usize>,
        d_clock: f64,
        (lam, w): (f64, f64),
    ) -> (f64, bool) {
        if self.win.is_none() {
            return (w, false);
        }
        self.windowed_row(x, label, d_clock, (lam, w))
    }

    /// Out of line: a row without a window pays the test above alone.
    #[inline(never)]
    fn windowed_row(
        &mut self,
        x: &[f64],
        label: Option<usize>,
        d_clock: f64,
        (lam, w): (f64, f64),
    ) -> (f64, bool) {
        let (Some(win), mut live) = self.beside(x, label, (lam, w)) else {
            return (w, false);
        };
        if !win.snaps.next_is_late() {
            win.snaps.learn(&mut win.clock, d_clock, &[lam], &mut live);
            return (w, false);
        }
        // A row older than the newest block, learned when its label came
        // (PLAN 670): taken into the block of its own time, with no step. A
        // class's prior is its first row's, by the rows' own times.
        let count = |sums: &ClassMoments| label.and_then(|c| sums.rows_of(c));
        let went = win
            .snaps
            .absorb_late(&[lam], &mut live, count, |sums, f, first| {
                sums.fill();
                let w = w / f[0];
                sums.n_eff += w;
                let Some(c) = label else { return };
                if let Some(m) = sums.classes.get_mut(c) {
                    m.absorb(x, w);
                    if first {
                        m.begin_with(w);
                    }
                } else if let Some(m) = sums.diag_classes.get_mut(c) {
                    m.absorb(x, w);
                    if first {
                        m.begin_with(w);
                    }
                }
            });
        match went {
            crate::window::Late::Live { first } => (w, first),
            _ => (0.0, false),
        }
    }

    /// The window's older sums, oldest first, each with the factor that
    /// brings its weights to the last learned row.
    pub(super) fn older(&self) -> impl Iterator<Item = (&ClassMoments, f64)> + '_ {
        let (front, run) = match self.win.as_ref() {
            Some(win) => win.snaps.parts(),
            None => (None, None),
        };
        // The front's factor is to the closed blocks' row where there are
        // any, whose own is to the last learned row's.
        let to_run = run.map_or(1.0, |(_, f)| f[0]);
        let front = front.map(move |(s, f)| (s, f[0] * to_run));
        front.into_iter().chain(run.map(|(s, f)| (s, f[0])))
    }

    /// EW weight of every accepted row so far: the `n_eff` the next row
    /// reports. Under a `window`, the weight *inside* it, as every windowed
    /// model reports it: the class weights, means and covariances a row is
    /// scored on are windowed, and the `min_weight` gate and the reported
    /// count are too (review 2026-09-12, S14).
    pub fn n_eff(&self) -> f64 {
        if self.win.is_none() {
            return self.n_eff;
        }
        self.older().fold(self.n_eff, |w, (s, f)| w + f * s.n_eff)
    }

    /// The labelled rows' weight, the sum of its squares and their count,
    /// inside the window under one.
    pub(super) fn labelled(&self) -> (f64, f64, u64) {
        let full = (self.classes.iter()).map(|c| (c.n_eff(), c.q_sum(), c.rows_learned()));
        let diag = (self.diag_classes.iter()).map(|c| (c.n_eff(), c.q_sum(), c.rows_learned()));
        let live = full.chain(diag).fold((0.0, 0.0, 0), |(w, q, n), c| {
            (w + c.0, q + c.1.unwrap_or(c.0), n + c.2)
        });
        if self.win.is_none() {
            return live;
        }
        self.older().fold(live, |(w, q, n), (s, f)| {
            let of = s.labelled();
            (w + f * of.0, q + f * f * of.1, n + of.2)
        })
    }

    /// [`Self::label_kish`] under a window: where the squares are below the
    /// doubles beside a weight that is not, the count of rows.
    pub(super) fn window_kish(&self) -> f64 {
        let (w, q, rows) = self.labelled();
        if no_weight(w) {
            0.0
        } else if q < f64::MIN_POSITIVE {
            rows as f64
        } else {
            w * (w / q)
        }
    }

    /// Each class's accumulator over the window's rows, or `None` when there
    /// is no window or the model's own hold every row of it: they are then
    /// read as they stand, the numbers of no window. Computed once per
    /// scoring call: the per-class pooling is `O(k^2)` and the factorization
    /// that follows is `O(k^3)`. A class's precision prior is the window's
    /// own, its first row inside at that row's weight.
    pub(super) fn view(&self) -> Option<View> {
        let mut view = View::default();
        self.view_into(&mut view).then_some(view)
    }

    /// [`Self::view`] into `view`, written over in place once it has its
    /// classes; `false` where `view` is `None`, and then `view` is not read.
    pub(super) fn view_into(&self, view: &mut View) -> bool {
        let Some(win) = self.win.as_ref() else {
            return false;
        };
        let View {
            classes,
            diag,
            closed,
        } = view;
        let Some((f, older)) = win.snaps.closed(closed) else {
            return false;
        };
        if no_weight(f[0] * older.n_eff) {
            return false;
        }
        if classes.len() != self.classes.len() {
            classes.clone_from(&self.classes);
        }
        for ((out, live), older) in classes.iter_mut().zip(&self.classes).zip(&older.classes) {
            out.set_pooled(live, older, f[0]);
        }
        if diag.len() != self.diag_classes.len() {
            diag.clone_from(&self.diag_classes);
        }
        for ((out, live), older) in
            (diag.iter_mut().zip(&self.diag_classes)).zip(&older.diag_classes)
        {
            out.set_pooled(live, older, f[0]);
        }
        if let Some((f, bounds)) = win.snaps.rounding() {
            let of = || bounds.chunks(self.moment_width().max(1));
            classes
                .iter_mut()
                .zip(of())
                .for_each(|(c, b)| c.judge(b, f));
            diag.iter_mut().zip(of()).for_each(|(c, b)| c.judge(b, f));
        }
        true
    }

    /// How many slots each class's moments are of.
    pub(super) fn moment_width(&self) -> usize {
        let full = self.classes.first().map(EwCov::k);
        full.or_else(|| self.diag_classes.first().map(EwCovDiag::k))
            .unwrap_or(0)
    }

    /// The window of a state saved before its sums were its own made one
    /// whose are: each snapshot, every class before its row, becomes the
    /// classes' sums from that row on, by the subtraction the state was read
    /// by, so the first read after the load is the one it would have made.
    pub(super) fn convert_window(&mut self) {
        let Some(mut win) = self.win.take() else {
            return;
        };
        if !win.snaps.is_of_prefixes() {
            self.win = Some(win);
            return;
        }
        let (firsts, decay, clock) = (win.firsts.take(), self.cfg.decay, win.clock);
        let now = win.snaps.product(0);
        let prior = |c: usize, rows: Option<u64>| {
            firsts.as_ref().and_then(|v| v.get(c)?.prior(rows?, now?))
        };
        let k = self.moment_width();
        let all = k * self.classes.len().max(self.diag_classes.len());
        // The snapshots come newest first, and a cadence caps the rows from
        // one to the next.
        let (cap, mut snapshots) = (win.snaps.cadence().row_cap(), 0_u64);
        win.snaps.convert(1, all, |at, f, old, bounds| {
            snapshots += 1;
            let most = cap.map(|rows| snapshots.saturating_mul(rows as u64));
            let f = f.map_or_else(|| decay.factor(clock - at.clock), |f| f[0]);
            let left = self.n_eff - f * old.n_eff;
            let whole = old.n_eff == 0.0;
            let none = left <= crate::window::EMPTY_FRACTION * self.n_eff || !left.is_finite();
            let n_eff = match (whole, none) {
                (true, _) => self.n_eff,
                (_, true) => 0.0,
                _ => left,
            };
            let since = |rows: Option<u64>, live: u64| Some(live.saturating_sub(rows.unwrap_or(0)));
            let classes = self.classes.iter().zip(&old.classes).enumerate();
            let classes = classes.map(|(c, (cov, old))| {
                let held = Moments::held(cov, 1.0);
                let held = if whole {
                    held
                } else if let Some(mut cut) =
                    crate::window::since(cov, old, f, &mut bounds[c * k..][..k])
                {
                    if let Some(sum) = prior(c, old.rows) {
                        cut.set_window_prior(sum);
                    }
                    Moments::held(&cut, 1.0)
                } else {
                    return held.emptied();
                };
                Moments {
                    rows: since(old.rows, cov.rows_learned()),
                    ..held
                }
            });
            let classes = classes.collect();
            let diag = self.diag_classes.iter().zip(&old.diag_classes);
            // Every row since the snapshot decayed each class, one with no
            // label too, which no class counts. Where the cadence caps none
            // they are the labelled ones by the share those have of the weight.
            let labelled: u64 = (diag.clone())
                .map(|(cov, old)| cov.rows_learned().saturating_sub(old.rows.unwrap_or(0)))
                .sum();
            let decays = labelled.max(most.unwrap_or_else(|| {
                let of = (diag.clone()).map(|(cov, old)| cov.n_eff() - f * old.w);
                (labelled as f64 * (left / of.sum::<f64>())) as u64
            }));
            let diag = diag.enumerate();
            let diag = diag.map(|(c, (cov, old))| {
                let held = DiagMoments::held(cov, 1.0);
                let held = if whole {
                    held
                } else if let Some(mut cut) =
                    crate::window::since_diag(cov, old, f, decays, &mut bounds[c * k..][..k])
                {
                    if let Some(sum) = prior(c, old.rows) {
                        cut.set_window_prior(sum);
                    }
                    DiagMoments::held(&cut, 1.0)
                } else {
                    return DiagMoments::none(cov.k(), held.prior);
                };
                DiagMoments {
                    rows: since(old.rows, cov.rows_learned()),
                    ..held
                }
            });
            ClassMoments {
                n_eff,
                classes,
                diag_classes: diag.collect(),
                of: None,
            }
        });
        self.win = Some(win);
        self.clear_rows();
        // A window's intensity reads its own rows' size, not this.
        for st in self.shrink.iter_mut().flatten() {
            st.kish = None;
        }
    }
}
