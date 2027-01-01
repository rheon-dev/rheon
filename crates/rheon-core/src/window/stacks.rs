//! A window whose sums are of the rows inside it, and of nothing else
//! ([`Stacks`]).
//!
//! **Why not a subtraction.** A window read as `(all history) - (the history
//! before the window)` ([`super::Snapshots`]) keeps the rounding of every row
//! that ever passed, magnified by the live weight over the window's. A value
//! `d` spreads off leaves `1e-16 d²` in its column's variance for good, and so
//! does a long history at `half_life=inf` with no far value in it: with a row
//! index as a feature and a window of 200 rows, `ewridge`'s prediction was
//! `1.5e-3` of a residual's spread from a refit of the window after two
//! million rows, and after twenty million the index's variance read 0. So
//! here nothing is ever subtracted: a row leaves by the sums that hold it
//! being dropped.
//!
//! **Two stacks.** The window is a *front*, the older part, and a *back*, the
//! newer. The rows are taken in blocks, one a snapshot of the cadence
//! ([`Cadence`]), each keyed by the place of its first row, so the rows a read
//! holds are those of every block whose first row is inside.
//!
//! ```text
//! front   [b1 + b2 + b3] [b2 + b3] [b3]     each block pooled with the later
//!                                          ones of the front, oldest on top
//! back    [b4] [b5] [b6]                    each block's own sums
//! live    b4 + b5 + b6                      the model's accumulator, running
//! ```
//!
//! A read is the front's top pooled with the live sums:
//!
//! ```text
//! W = W1 + W2,  a = W1/W,  b = W2/W,  d = m2 - m1
//! m = m1 + b d,   C = a C1 + b C2 + a b d dᵀ
//! ```
//!
//! sums of like signs all, so no digit is lost. A block that leaves pops the
//! front's top. When the front is empty and the oldest block of the back has
//! left, the window *turns over*: the back's blocks still inside are pooled
//! newest first, each running sum one entry of the new front, and the live
//! sums start again from nothing. That row does one pooling a block held, and
//! no other row does more than one, so the work is one pooling a block over
//! the stream.
//!
//! **Decay.** A mean and a co-moment do not move under a decay, only the
//! weights do, by one factor a row. Each entry keeps the running products of
//! the factors at the row its weights are of ([`Product`]), and is brought
//! forward by their ratio.
//!
//! **Under a coarse cadence** the live sums are the newest block's alone, the
//! *open* one, and the back's closed blocks are pooled in `run`: a block is
//! then closed by one copy, and a row still updates one accumulator. The
//! front's top and `run` change only when a block closes or leaves, so a
//! reader pools the two once and keeps the result ([`Stacks::closed`]).
//!
//! **When the window turns over changes no number.** A pooling's rounding
//! depends on the blocks and on the frame it is formed in, the products of
//! the last learned row, not on which read asked for it. So a read without a
//! row learned after it (a row of weight 0, a chunk's edge, a saved state)
//! leaves what the next read would have made, and a read that may not change
//! the state forms the same sums in a copy ([`Stacks::cut_copy_at`]).

use std::cmp::Ordering;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use serde::{Deserialize, Serialize};

use super::flat::{Ring, Stack};
use super::{
    At, Bytes, Cadence, CutKey, Entry, Footprint, Limit, Offer, Pack, Products, Snapshots,
    WindowBudget, WindowClosed, WindowShadow,
};
use crate::Stamp;

/// The sums of some of a window's rows, which can be pooled with those of
/// others.
pub trait Aggregate: Pack + Footprint + Clone {
    /// `self` with the rows of `other` too, `other`'s weights first scaled by
    /// `f`, one factor a decay the model keeps. `older` says whether those
    /// rows came before `self`'s, which only what a model keeps of its first
    /// row reads.
    fn pool_in(&mut self, other: &Self, f: &[f64], older: bool);

    /// [`Self::pool_in`] of the older `other`, written over `out`, whose
    /// room is reused.
    fn pool_into(&self, other: &Self, f: &[f64], out: &mut Self) {
        out.clone_from(self);
        out.pool_in(other, f, true);
    }

    /// Sums of `self`'s shape that hold no row.
    fn emptied(&self) -> Self;

    /// Write into `out` the words of `newer` with the rows of the older
    /// `block` too, as [`Self::pool_in`] forms them, to the bit: each of the
    /// two is the words [`Pack::pack`] wrote and their dimensions, and what
    /// is written has `newer`'s. `false`, `out` then to be passed over, where
    /// the two are not of the shapes this takes, which are decoded instead.
    /// Only sums whose [`Footprint`] is their shape's may answer `true`.
    fn pool_words(
        _out: &mut [f64],
        _newer: (&[f64], &[usize]),
        _block: (&[f64], &[usize]),
        _f: &[f64],
    ) -> bool {
        false
    }
}

impl Aggregate for Bytes {
    fn pool_in(&mut self, other: &Self, _: &[f64], _: bool) {
        self.0 = self.0.max(other.0);
    }

    fn emptied(&self) -> Self {
        *self
    }
}

/// The model's side of a learned row: its live sums, and the row.
pub trait Live<S> {
    /// The row as a block of its own, its weight the row's.
    fn row(&self) -> impl Offer<S> + '_;

    /// The live sums decayed to the row, which they do not hold yet.
    fn sums(&self) -> S;

    /// [`Self::sums`] written over `out`, whose room is reused.
    fn sums_into(&self, out: &mut S) {
        *out = self.sums();
    }

    /// The live sums back to holding no row.
    fn clear(&mut self);
}

/// Where a late row went ([`Stacks::absorb_late`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Late {
    /// Into a block the live sums hold: the model learns it into them, with
    /// no step of decay. `first` is whether they then begin with it: every
    /// row of its kind they hold is of a later block.
    Live { first: bool },
    /// Into sums the window keeps: the model learns nothing.
    Held,
    /// Older than every block of the window, so in none.
    Outside,
}

/// Sums lent to a ring, which writes them as words.
struct Lent<'a, S>(&'a S);

impl<S> Clone for Lent<'_, S> {
    fn clone(&self) -> Self {
        Self(self.0)
    }
}

impl<S: Aggregate> Offer<S> for Lent<'_, S> {
    fn bytes(&self) -> usize {
        self.0.footprint()
    }

    fn write(&self, out: &mut super::Packer) {
        self.0.pack(out);
    }

    fn into_snapshot(self) -> S {
        self.0.clone()
    }
}

/// The sums a block is closed through, kept so that the next allocates none:
/// its own, and the pooling before the last.
struct Closing<S> {
    sums: Option<S>,
    run: Option<S>,
}

impl<S> Default for Closing<S> {
    fn default() -> Self {
        Self {
            sums: None,
            run: None,
        }
    }
}

/// The newest block under a coarse cadence, whose sums are the model's live
/// ones: its place, and the bytes the budget counts of it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Open {
    clock: f64,
    stamp: Stamp,
    bytes: usize,
}

/// What rounding can have left in the sums a state saved before the stacks
/// brought ([`Stacks::convert`]): a bound per moment, times the weight, as of
/// `decay`, which holds while the oldest block inside is no younger than
/// `last`, the newest of that state's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Rounding {
    decay: Products,
    last: Stamp,
    of: Vec<f64>,
}

/// The room of a window whose state was saved before the stacks and fitted
/// its budget: a block counts more bytes than the snapshot it was made of did,
/// so a window full to its budget is past it once converted. Its load refuses
/// and thins nothing (rule 5: every state loads), and it may hold as many
/// `bytes` as it was converted to. A block past that is refused, or has the
/// window thinned to the budget itself, which holds from there.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Room {
    /// The bytes of the budget it fitted. A smaller one given later is the
    /// caller's, and holds.
    under: f64,
    bytes: usize,
}

/// A window, and how often its sums have changed. A copy is another window,
/// which goes its own way: a reader's space may pass from one to the next, or
/// between the fits of several targets, whose windows change on the same rows.
#[derive(Debug)]
struct Version([u64; 2]);

impl Default for Version {
    fn default() -> Self {
        static WINDOWS: AtomicU64 = AtomicU64::new(0);
        Self([WINDOWS.fetch_add(1, Relaxed), 0])
    }
}

impl Clone for Version {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// A window's rows as two stacks of sums (the module docs).
#[derive(Clone)]
pub struct Stacks<S: Aggregate> {
    window: f64,
    every: usize,
    spacing: f64,
    closed: WindowClosed,
    /// Rows since the newest block began, counted in the stream.
    since: usize,
    front: Stack<S>,
    /// The closed blocks after the front's, oldest first. At one block a row
    /// each is that row alone.
    back: Ring<S>,
    /// The back's blocks pooled, under a coarse cadence: with the products
    /// their weights are of. At one block a row the live sums hold them.
    run: Option<(Products, S)>,
    open: Option<Open>,
    /// The running products of the factors the model's sums have decayed by
    /// ([`super::Product`]), one a decay.
    decay: Products,
    /// Whether a read found no block inside the window ([`Self::settle`]).
    emptied: bool,
    /// The newest learned row's stamp where it is newer than the newest
    /// block's: a row older than it is late ([`Self::next_is_late`]).
    newest_learned: Option<Stamp>,
    /// The ring of a state saved before the stacks, until the model it
    /// belongs to converts it ([`Self::take_prefixes`]).
    prefixes: Option<Box<Ring<S>>>,
    /// Only while the window holds blocks of such a state.
    rounding: Option<Box<Rounding>>,
    /// The bytes of such a state's snapshots as it was saved, from
    /// [`Self::convert`] until a budget is set. Not state.
    was: Option<usize>,
    room: Option<Room>,
    limit: Limit,
    next: Option<Stamp>,
    /// Moved whenever the front's top or `run` is: what a reader's kept
    /// pooling of the two is good for. Not state.
    version: Version,
    closing: super::Kept<Closing<S>>,
}

impl<S: Aggregate + PartialEq> PartialEq for Stacks<S> {
    fn eq(&self, o: &Self) -> bool {
        self.window == o.window
            && self.every == o.every
            && self.spacing == o.spacing
            && self.closed == o.closed
            && self.since == o.since
            && self.front.len() == o.front.len()
            && self.front.entries().eq(o.front.entries())
            && self.back == o.back
            && self.run == o.run
            && self.open == o.open
            && self.decay == o.decay
            && self.emptied == o.emptied
            && self.newest_learned == o.newest_learned
            && self.prefixes == o.prefixes
            && self.rounding == o.rounding
            && self.room == o.room
    }
}

impl<S: Aggregate + std::fmt::Debug> std::fmt::Debug for Stacks<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stacks")
            .field("window", &self.window)
            .field("cadence", &self.cadence())
            .field("closed", &self.closed)
            .field("since", &self.since)
            .field("front", &self.front.entries().collect::<Vec<_>>())
            .field("back", &self.back)
            .field("run", &self.run)
            .field("open", &self.open)
            .field("decay", &self.decay)
            .field("emptied", &self.emptied)
            .field("newest_learned", &self.newest_learned)
            .field("rounding", &self.rounding)
            .field("room", &self.room)
            .finish()
    }
}

/// Sums a read pools, with the factors that bring their weights to its row
/// ([`Stacks::parts`]).
pub type Part<'a, S> = Option<(&'a S, [f64; 2])>;

/// The front's top and the closed blocks of the back pooled, kept by a
/// reader between rows ([`Stacks::closed`]). Scratch, not state.
#[derive(Debug, Clone)]
pub struct Closed<S> {
    /// The [`Stacks::version`] they are the pooling of.
    of: Option<[u64; 2]>,
    sums: Option<S>,
    /// The front's top, decoded whole where the front holds only its counts
    /// so, and the version it is of.
    top: Option<S>,
    top_of: Option<[u64; 2]>,
}

impl<S> Default for Closed<S> {
    fn default() -> Self {
        Self {
            of: None,
            sums: None,
            top: None,
            top_of: None,
        }
    }
}

impl<S: Aggregate> Stacks<S> {
    /// A window of `window` clock units whose blocks begin on `cadence`
    /// ([`Snapshots::with_cadence`], whose refusals are this one's).
    pub fn with_cadence(window: f64, cadence: Cadence) -> Result<Self, String> {
        Snapshots::<Bytes>::with_cadence(window, cadence)?;
        Ok(Self {
            window,
            every: cadence.rows,
            spacing: cadence.spacing,
            closed: WindowClosed::default(),
            since: usize::MAX,
            front: Stack::new(),
            back: Ring::new(),
            run: None,
            open: None,
            decay: Products::default(),
            emptied: false,
            newest_learned: None,
            prefixes: None,
            rounding: None,
            was: None,
            room: None,
            limit: Limit::default(),
            next: None,
            version: Version::default(),
            closing: super::Kept::default(),
        })
    }

    pub fn window(&self) -> f64 {
        self.window
    }

    /// Set the edge ([`WindowClosed`]), before the first row.
    pub fn set_closed(&mut self, closed: WindowClosed) {
        self.closed = closed;
    }

    /// Which edge holds a row exactly one window old.
    pub fn edge(&self) -> WindowClosed {
        self.closed
    }

    /// The cadence the blocks begin on: the one given, doubled by any
    /// thinning ([`WindowBudget`]).
    pub fn cadence(&self) -> Cadence {
        Cadence {
            spacing: self.spacing,
            rows: self.every,
        }
    }

    /// Whether every row is a block of its own.
    #[inline]
    fn each_row(&self) -> bool {
        self.every == 1
    }

    /// The blocks held.
    pub fn len(&self) -> usize {
        self.front.len() + self.back.len() + usize::from(self.open.is_some())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Each block's clock, stamp and counted bytes, oldest first.
    fn places(&self) -> impl Iterator<Item = (f64, Stamp, usize)> + '_ {
        self.front
            .places()
            .chain(self.back.places())
            .chain(self.open.iter().map(|o| (o.clock, o.stamp, o.bytes)))
    }

    /// The oldest block's stamp.
    #[inline]
    fn oldest(&self) -> Option<Stamp> {
        self.front
            .top()
            .or_else(|| self.back.front())
            .map(|e| e.stamp)
            .or_else(|| self.open.map(|o| o.stamp))
    }

    /// The newest block's place, which the spacing is measured from.
    pub(crate) fn newest(&self) -> Option<At> {
        self.open
            .map(|o| (o.clock, o.stamp))
            .or_else(|| self.back.back_place())
            .or_else(|| self.front.newest())
            .map(|(clock, stamp)| At { clock, stamp })
    }

    /// Where the last read cut the window: the oldest block's stamp.
    pub fn boundary_stamp(&self) -> Option<Stamp> {
        self.oldest()
    }

    #[inline]
    fn left(&self, now: Stamp, stamp: Stamp) -> bool {
        self.closed.has_left(now, stamp, self.window)
    }

    /// Whether a row at `now`, `since` rows after the newest block began,
    /// begins one ([`Snapshots`]' rule).
    fn due(&self, since: usize, now: Stamp) -> bool {
        self.emptied
            || self.newest().is_none_or(|at| {
                since >= self.every
                    || now.cmp_span(at.stamp, self.spacing) != Ordering::Less
                    || self.left(now, at.stamp)
            })
    }

    /// The next learned row's stamp ([`Snapshots::stamp_next`]).
    pub fn stamp_next(&mut self, stamp: Stamp) {
        self.next = Some(stamp);
    }

    /// The place of the next learned row ([`Snapshots::next_at`]).
    pub fn next_at(&self, clock: f64, d_clock: f64) -> At {
        let clock = clock + d_clock;
        At {
            clock,
            stamp: self.next.unwrap_or(Stamp::from(clock)),
        }
    }

    /// The window's rows that the live sums do not hold, pooled, and the
    /// factors that bring their weights to the last learned row: `None`
    /// where the live sums hold every row of the window, and are then its
    /// sums to the bit. `kept` keeps the pooling a coarse cadence needs from
    /// one read to the next.
    pub fn closed<'a>(&'a self, kept: &'a mut Closed<S>) -> Option<([f64; 2], &'a S)> {
        match (self.front.top(), &self.run) {
            (None, None) => None,
            (Some(e), None) => {
                let s = self.whole_top(&mut kept.top, &mut kept.top_of)?;
                Some((self.decay.factors(e.decay).0, s))
            }
            (None, Some((at, run))) => Some((self.decay.factors(*at).0, run)),
            (Some(e), Some((at, run))) => {
                if kept.of != Some(self.version.0) || kept.sums.is_none() {
                    let (f, n) = at.factors(e.decay);
                    let s = kept.sums.get_or_insert_with(|| run.emptied());
                    let top = self.whole_top(&mut kept.top, &mut kept.top_of)?;
                    run.pool_into(top, &f[..n], s);
                    kept.of = Some(self.version.0);
                }
                (kept.sums.as_ref()).map(|s| (self.decay.factors(*at).0, s))
            }
        }
    }

    /// The sums of the front's top, decoded into `kept` once a version where
    /// the front holds only its counts so.
    fn whole_top<'a>(
        &'a self,
        kept: &'a mut Option<S>,
        of: &mut Option<[u64; 2]>,
    ) -> Option<&'a S> {
        self.front.read_whole();
        if self.front.top_is_whole() {
            return self.front.top().map(|e| &e.snap);
        }
        if *of != Some(self.version.0) || kept.is_none() {
            self.front.top_into(kept);
            *of = Some(self.version.0);
        }
        kept.as_ref()
    }

    /// The parts [`Self::closed`] pools, oldest first, each with the factors
    /// to the last learned row, for a reader that needs the counts alone
    /// ([`super::Pack::refill_counts`]; the rest is not decoded); the
    /// weight of the two together is `f_run (f w_front + w_run)`, `f` the
    /// third number's.
    pub fn parts(&self) -> (Part<'_, S>, Part<'_, S>) {
        let front = self.front.top();
        match &self.run {
            None => (
                front.map(|e| (&e.snap, self.decay.factors(e.decay).0)),
                None,
            ),
            Some((at, run)) => (
                front.map(|e| (&e.snap, at.factors(e.decay).0)),
                Some((run, self.decay.factors(*at).0)),
            ),
        }
    }

    /// Whether a read at `now` holds fewer blocks than the window does.
    #[inline]
    pub fn moves_at(&self, now: Stamp) -> bool {
        !self.emptied && self.oldest().is_some_and(|s| self.left(now, s))
    }

    /// [`Snapshots::cut_key_at`].
    pub fn cut_key_at(&self, now: Stamp) -> CutKey {
        if self.emptied {
            return CutKey::EMPTIED;
        }
        if !self.moves_at(now) {
            return CutKey::UNMOVED;
        }
        let mut last_out = None;
        for (i, (_, stamp, _)) in self.places().enumerate() {
            if !self.left(now, stamp) {
                return CutKey {
                    at: i as u64,
                    then: Some(now),
                    last_out,
                    first_in: Some(stamp),
                    lam_bits: 0,
                };
            }
            last_out = Some(stamp);
        }
        CutKey {
            at: u64::MAX,
            then: Some(now),
            last_out,
            first_in: None,
            lam_bits: 0,
        }
    }

    /// [`Snapshots::cut_holds`].
    pub fn cut_holds(&self, now: Stamp, key: &CutKey) -> bool {
        if self.emptied {
            return key.at == u64::MAX;
        }
        if !self.moves_at(now) {
            return key.at == 0;
        }
        let Some(then) = key.then else {
            return false;
        };
        key.at != 0
            && now.cmp_span(then, 0.0) != Ordering::Less
            && key.last_out.is_some_and(|s| self.left(now, s))
            && key.first_in.is_none_or(|s| !self.left(now, s))
    }

    /// Whether the last read found no block inside the window, whose sums
    /// are then of no row.
    #[inline]
    pub fn is_emptied(&self) -> bool {
        self.emptied
    }

    /// Bring the window to a read at `now`, the stamp of the row about to be
    /// predicted: the blocks that have left are dropped, and where none is
    /// left the window is empty until a row is learned, which begins a block
    /// whatever the cadence. Whether anything left.
    pub fn settle(&mut self, now: Stamp, live: &mut impl Live<S>) -> bool {
        if !self.moves_at(now) {
            return false;
        }
        self.leave(now, live);
        self.emptied = self.is_empty();
        true
    }

    /// Drop the blocks that have left the window at `now`, turning it over
    /// where the front has none left and the back's oldest has gone.
    fn leave(&mut self, now: Stamp, live: &mut impl Live<S>) {
        let fronted = !self.front.is_empty();
        while self.front.top().is_some_and(|e| self.left(now, e.stamp)) {
            self.uncount_top();
        }
        if !self.front.is_empty() {
            return;
        }
        if fronted && self.newest().is_none() {
            // The front's newest block was the window's, so any rows learned
            // since are of it, and leave with it.
            live.clear();
            return;
        }
        if !self.back.front().is_some_and(|e| self.left(now, e.stamp)) {
            if self.back.is_empty() && self.open.is_some_and(|o| self.left(now, o.stamp)) {
                self.open = None;
                self.limit.held = 0;
                live.clear();
            }
            return;
        }
        while self.back.front().is_some_and(|e| self.left(now, e.stamp)) {
            if let Some(bytes) = self.back.pop_front() {
                self.limit.held = self.limit.held.saturating_sub(bytes);
            }
        }
        self.turn_over(live);
        if self.open.is_some_and(|o| self.left(now, o.stamp)) {
            self.open = None;
            self.limit.held = 0;
            live.clear();
        }
    }

    fn uncount_top(&mut self) {
        if let Some(bytes) = self.front.drop_top() {
            self.limit.held = self.limit.held.saturating_sub(bytes);
        }
        if self.rounding.is_some() && self.rounding().is_none() {
            self.rounding = None;
        }
        self.version.0[1] += 1;
    }

    /// The bounds of [`Self::convert`], and the factor that brings them to
    /// the last learned row, as it does a weight: `None` in a window whose
    /// sums are all of its own rows, which hold no such rounding.
    #[inline]
    pub fn rounding(&self) -> Option<(f64, &[f64])> {
        let r = self.rounding.as_deref()?;
        let top = self.front.top()?;
        (top.stamp.cmp_span(r.last, 0.0) != Ordering::Greater)
            .then(|| (self.decay.factors(r.decay).0[0], r.of.as_slice()))
    }

    /// Whether the bounds kept, if any, are `n` that can be read.
    pub fn rounding_fits(&self, n: usize) -> bool {
        (self.rounding.as_deref())
            .is_none_or(|r| r.of.len() == n && r.of.iter().all(|b| b.is_finite() && *b >= 0.0))
    }

    /// Every closed block of the back pooled into a new front, the front
    /// being empty.
    fn turn_over(&mut self, live: &mut impl Live<S>) {
        self.front.build(&mut self.back, self.decay);
        if let Some((_, run)) = self.run.take() {
            self.closing.get().run = Some(run);
        }
        self.version.0[1] += 1;
        if self.each_row() {
            live.clear();
        }
        self.limit.held = self.bytes();
        if self.thins(self.limit.held) && self.len() > 1 {
            self.thin(None, live);
        }
    }

    /// What a learned row does to the window, `d_clock` past the model's
    /// `clock`, before the live sums learn it: the blocks that have left go,
    /// each running product takes its factor of `lams`, one a decay the
    /// model keeps, and the row begins a block where one is due.
    pub fn learn(&mut self, clock: &mut f64, d_clock: f64, lams: &[f64], live: &mut impl Live<S>) {
        let at = self.next_at(*clock, d_clock);
        self.next = None;
        self.take_products(lams, false);
        // In the frame of the last learned row, as a read at this row's
        // stamp forms it.
        if self.moves_at(at.stamp) {
            self.leave(at.stamp, live);
        }
        self.decay.take(lams);
        self.offer(at, live);
        self.note_learned(at.stamp);
        *clock = at.clock;
    }

    /// Start the products at the first learned row, and take `lams`.
    fn take_products(&mut self, lams: &[f64], take: bool) {
        if self.decay.len() != lams.len() {
            self.decay = Products::ones(lams.len());
        }
        if take {
            self.decay.take(lams);
        }
    }

    fn offer(&mut self, at: At, live: &mut impl Live<S>) {
        self.emptied = false;
        self.since = self.since.saturating_add(1);
        if self.limit.over.is_some() || !self.due(self.since, at.stamp) {
            return;
        }
        self.since = 0;
        self.close(live);
        let row = live.row();
        let bytes = row.bytes();
        let held = self.limit.held + bytes;
        if self.refuses(held) {
            self.limit.over = Some(held);
            return;
        }
        if self.thins(held) {
            drop(row);
            self.thin(Some(bytes), live);
        }
        if self.each_row() {
            let row = live.row();
            self.back.push_offer(at.clock, at.stamp, self.decay, row);
        } else {
            self.open = Some(Open {
                clock: at.clock,
                stamp: at.stamp,
                bytes,
            });
        }
        self.limit.held += bytes;
    }

    /// Close the newest block under a coarse cadence, whose rows the live
    /// sums hold, before the next begins.
    fn close(&mut self, live: &mut impl Live<S>) {
        if self.each_row() {
            return;
        }
        if let Some(open) = self.open.take() {
            let mut kept = self.closing.take();
            let work = kept.get();
            match work.sums.as_mut() {
                Some(sums) => live.sums_into(sums),
                None => work.sums = Some(live.sums()),
            }
            if let Some(sums) = &work.sums {
                let run = match self.run.take() {
                    Some((then, earlier)) => {
                        let (f, n) = self.decay.factors(then);
                        let mut run = work.run.take().unwrap_or_else(|| sums.emptied());
                        sums.pool_into(&earlier, &f[..n], &mut run);
                        work.run = Some(earlier);
                        run
                    }
                    None => match work.run.take() {
                        Some(mut run) => {
                            run.clone_from(sums);
                            run
                        }
                        None => sums.clone(),
                    },
                };
                self.run = Some((self.decay, run));
                self.limit.held = self.limit.held.saturating_sub(open.bytes) + sums.footprint();
                self.back
                    .push_offer(open.clock, open.stamp, self.decay, Lent(sums));
            }
            self.closing.put(kept);
        } else if !self.front.is_empty() && self.back.is_empty() {
            // The newest block is the front's bottom, as a converted state's
            // is: its later rows join it in every entry, each of which holds
            // it.
            let sums = live.sums();
            let decay = self.decay;
            self.edit_front(usize::MAX, |e, _| {
                let (f, n) = decay.factors(e.decay);
                let mut now = sums.clone();
                now.pool_in(&e.snap, &f[..n], true);
                (e.decay, e.snap) = (decay, now);
            });
        } else {
            return;
        }
        self.version.0[1] += 1;
        live.clear();
    }

    /// Rewrite the front's `n` oldest entries.
    ///
    /// `edit` is handed the sums past them too, where there are any.
    fn edit_front(&mut self, n: usize, mut edit: impl FnMut(&mut Entry<S>, Option<&S>)) {
        let mut out = Vec::new();
        while out.len() < n {
            let Some(e) = self.front.pop() else {
                break;
            };
            out.push(e);
        }
        let then = self.front.nth_entry(0).map(|e| e.snap);
        for mut e in out.into_iter().rev() {
            edit(&mut e, then.as_ref());
            self.front.push(e);
        }
        self.version.0[1] += 1;
    }

    /// Keep [`Self::newest_learned`] after a row stamped `stamp`.
    fn note_learned(&mut self, stamp: Stamp) {
        let newest = match self.newest_learned {
            Some(n) if n.cmp_span(stamp, 0.0) == Ordering::Greater => n,
            _ => stamp,
        };
        self.newest_learned = self
            .newest()
            .is_none_or(|back| back.stamp.cmp_span(newest, 0.0) == Ordering::Less)
            .then_some(newest);
    }

    /// Whether the row about to be learned is late: older than the newest
    /// block, or than the newest learned row ([`Snapshots::next_is_late`]).
    #[inline]
    pub fn next_is_late(&self) -> bool {
        let Some(t) = self.next.filter(|_| !self.emptied) else {
            return false;
        };
        let older = |s: Stamp| t.cmp_span(s, 0.0) == Ordering::Less;
        self.newest().is_some_and(|at| older(at.stamp)) || self.newest_learned.is_some_and(older)
    }

    /// Learn a late row into the block it belongs to, the newest that begins
    /// at or before it, so that a read holds it exactly while that block is
    /// inside. At one block a row it is a block of its own, in its place. It
    /// takes no step of decay: `lams` are the factors of none. Every sum the
    /// window keeps that holds the block takes the row, by `absorb`, handed
    /// the factors that bring that sum's weights to now and whether the sum
    /// then begins with the row; what the model's live sums do is the answer.
    ///
    /// `count` is how many rows of the late row's kind (its class, where the
    /// sums are kept a class) some sums hold, for a model whose sums know
    /// their first row apart (a precision prior read at its weight): a late
    /// row is first where none of its kind is of its own block or an older
    /// one. `None` for a model that asks nothing, whose blocks are then not
    /// read for it.
    pub fn absorb_late(
        &mut self,
        lams: &[f64],
        live: &mut impl Live<S>,
        count: impl Fn(&S) -> Option<u64>,
        mut absorb: impl FnMut(&mut S, &[f64], bool),
    ) -> Late {
        let Some(t) = self.next.take() else {
            return Late::Outside;
        };
        self.take_products(lams, true);
        self.since = self.since.saturating_add(1);
        if self.limit.over.is_some() {
            return Late::Outside;
        }
        let stamps: Vec<Stamp> = self.places().map(|(_, st, _)| st).collect();
        let keep = stamps.partition_point(|st| st.cmp_span(t, 0.0) != Ordering::Greater);
        let tie = keep > 0 && stamps[keep - 1].cmp_span(t, 0.0) == Ordering::Equal;
        let own = self.each_row() && !tie;
        if own {
            let held = self.limit.held + live.row().bytes();
            if self.refuses(held) {
                self.limit.over = Some(held);
                return Late::Outside;
            }
        }
        let fronts = self.front.len();
        let decay = self.decay;
        // Of the front's sums, `then` those of the blocks past the row's.
        let mut take = |e: &mut Entry<S>, then: Option<&S>| {
            let (f, n) = decay.factors(e.decay);
            let first = count(&e.snap).is_some_and(|n| n == then.and_then(&count).unwrap_or(0));
            absorb(&mut e.snap, &f[..n], first);
        };
        // Whether the closed sums of the back begin with the row: none of its
        // kind in the first `n` blocks there.
        let begins = |back: &Ring<S>, n: usize| {
            let mut blocks = back.entries().take(n);
            blocks.all(|e| count(&e.snap) == Some(0))
        };
        if own && keep >= fronts {
            // A block of the back.
            let row = live.row().into_snapshot();
            let mut later = Vec::new();
            while fronts + self.back.len() > keep {
                later.extend(self.back.pop_back());
            }
            let clock = later.last().map_or(0.0, |e: &Entry<S>| e.clock);
            let first = begins(&self.back, keep - fronts);
            self.back.push_offer(clock, t, decay, row);
            for e in later.into_iter().rev() {
                self.back.push_back(e);
            }
            return self.recount(live, Late::Live { first });
        }
        if own {
            let row = live.row().into_snapshot();
            self.version.0[1] += 1;
            let mut older = Vec::with_capacity(keep);
            for _ in 0..keep {
                older.extend(self.front.pop());
            }
            let next = self.front.nth_entry(0);
            let then = next.as_ref().map(|e| e.snap.clone());
            if let Some(mut e) = next {
                let (f, n) = decay.factors(e.decay);
                let mut snap = e.snap.emptied();
                snap.pool_in(&e.snap, &f[..n], false);
                snap.pool_in(&row, &[1.0; 2][..n], true);
                (e.stamp, e.decay, e.snap) = (t, decay, snap);
                self.front.push(e);
            }
            for mut e in older.into_iter().rev() {
                take(&mut e, then.as_ref());
                self.front.push(e);
            }
            return self.recount(live, Late::Held);
        }
        if keep == 0 {
            return Late::Outside;
        }
        if keep == stamps.len() && !self.each_row() {
            // The newest block, whose rows the live sums are: in the order
            // they are learned in.
            return Late::Live { first: false };
        }
        if keep <= fronts {
            self.edit_front(keep, take);
            return self.recount(live, Late::Held);
        }
        let mut later = Vec::new();
        while fronts + self.back.len() > keep {
            later.extend(self.back.pop_back());
        }
        let first = begins(&self.back, keep - fronts);
        if let Some(mut e) = self.back.pop_back() {
            let own = count(&e.snap) == Some(0);
            let (f, n) = decay.factors(e.decay);
            absorb(&mut e.snap, &f[..n], own);
            self.back.push_back(e);
        }
        for e in later.into_iter().rev() {
            self.back.push_back(e);
        }
        if self.each_row() {
            return self.recount(live, Late::Live { first });
        }
        if let Some((then, run)) = self.run.as_mut() {
            let (f, n) = decay.factors(*then);
            absorb(run, &f[..n], first);
            self.version.0[1] += 1;
        }
        self.recount(live, Late::Held)
    }

    /// Count the bytes again where a block came or grew out of its place,
    /// and hold them to the budget. `went` is where the row went, which a
    /// window that thins takes out of the live sums with their blocks.
    fn recount(&mut self, live: &mut impl Live<S>, went: Late) -> Late {
        self.limit.held = self.bytes();
        if self.refuses(self.limit.held) {
            self.limit.over = Some(self.limit.held);
        } else if self.thins(self.limit.held) && self.len() > 1 {
            self.thin(None, live);
            return Late::Held;
        }
        went
    }

    #[inline]
    fn refuses(&self, held: usize) -> bool {
        matches!(self.limit.budget, Some(b @ WindowBudget::Refuse(_)) if held as f64 > self.limit.most(&b))
    }

    #[inline]
    fn thins(&self, held: usize) -> bool {
        matches!(self.limit.budget, Some(b @ WindowBudget::Thin(_)) if held as f64 > self.limit.most(&b))
    }

    /// Thin the window until it fits its budget beside a block of `coming`
    /// bytes, where one is about to begin: every second block's place is
    /// given up, the newest kept, and the cadence in force doubled, as often
    /// as it takes. A block without a place of its own joins the one before
    /// it; the rows before the oldest place kept leave the window, early.
    ///
    /// Sums pooled together hold what either did, so a block can take more
    /// room than the blocks it was made of were counted at (a Gram for each
    /// target its newer rows told apart). It is thinned until what it holds
    /// fits: a state is saved as its load would thin it.
    fn thin(&mut self, coming: Option<usize>, live: &mut impl Live<S>) {
        let Some(limit) = self.limit.budget.map(|b| b.bytes()) else {
            return;
        };
        (self.room, self.limit.room) = (None, 0);
        loop {
            self.thin_once(limit, coming, live);
            let blocks = self.len() + usize::from(coming.is_some());
            if blocks <= 1 || (self.limit.held + coming.unwrap_or(0)) as f64 <= limit {
                return;
            }
        }
    }

    fn thin_once(&mut self, limit: f64, coming: Option<usize>, live: &mut impl Live<S>) {
        // At one block a row until now, the live sums hold the back's.
        let each_row = self.each_row();
        let bytes: Vec<usize> = self.places().map(|(_, _, b)| b).chain(coming).collect();
        let mut keep: Vec<usize> = (0..bytes.len()).collect();
        while keep.len() > 1 && keep.iter().map(|&i| bytes[i]).sum::<usize>() as f64 > limit {
            let n = keep.len();
            let mut i = 0;
            keep.retain(|_| {
                i += 1;
                (n - i).is_multiple_of(2)
            });
            self.every = self.every.saturating_mul(2);
            self.spacing *= 2.0;
        }
        let mut kept = vec![false; bytes.len()];
        for i in keep {
            kept[i] = true;
        }
        let fronts = self.front.len();
        let mut olds = Vec::new();
        for &keep in &kept[..fronts] {
            olds.extend(self.front.pop().filter(|_| keep));
        }
        self.front = Stack::new();
        let mut sums: Option<S> = None;
        let mut i = fronts + self.back.len();
        while let Some(e) = self.back.pop_back() {
            i -= 1;
            let acc = sums.get_or_insert_with(|| e.snap.emptied());
            let (f, n) = self.decay.factors(e.decay);
            acc.pool_in(&e.snap, &f[..n], true);
            if kept[i] {
                self.front.put(e.clock, e.stamp, self.decay, acc);
            }
        }
        for mut e in olds.into_iter().rev() {
            let (f, n) = self.decay.factors(e.decay);
            let mut acc = match &sums {
                Some(s) => s.clone(),
                None => e.snap.emptied(),
            };
            acc.pool_in(&e.snap, &f[..n], true);
            (e.snap, e.decay) = (acc, self.decay);
            self.front.put(e.clock, e.stamp, e.decay, &e.snap);
        }
        self.front.raise();
        if each_row {
            live.clear();
        }
        self.run = None;
        self.version.0[1] += 1;
        self.limit.held = self.bytes();
    }

    /// The window a read at `now` reads, for a copy of the model that a read
    /// without the step is answered from, and whether the model's live sums
    /// are inside it: where they are not, the copy's are of no row.
    pub fn cut_copy_at(&self, now: Stamp) -> (Self, bool) {
        let mut copy = Self {
            front: Stack::new(),
            back: Ring::new(),
            run: None,
            open: None,
            prefixes: None,
            rounding: None,
            was: None,
            room: None,
            limit: Limit::default(),
            next: None,
            ..self.bare()
        };
        if !self.moves_at(now) {
            if let Some(top) = self.front.nth_entry(0) {
                copy.front.push(top);
                copy.rounding.clone_from(&self.rounding);
            } else if let Some(stamp) = self.oldest() {
                copy.open = Some(Open {
                    clock: 0.0,
                    stamp,
                    bytes: 0,
                });
            }
            copy.run.clone_from(&self.run);
            return (copy, true);
        }
        let fronts = self.front.len();
        let blocks = fronts + self.back.len();
        let at = self
            .places()
            .position(|(_, stamp, _)| !self.left(now, stamp));
        let live = match at {
            None => {
                copy.emptied = true;
                false
            }
            Some(i) if i < fronts => {
                if let Some(e) = self.front.nth_entry(i) {
                    copy.front.push(e);
                }
                copy.rounding.clone_from(&self.rounding);
                copy.run.clone_from(&self.run);
                true
            }
            Some(i) if i == fronts && i < blocks => {
                // The front has gone, and nothing of the back.
                copy.open = self.oldest_after_front();
                copy.run.clone_from(&self.run);
                true
            }
            Some(i) if i < blocks => {
                let inside: Vec<Entry<S>> = self.back.entries().skip(i - fronts).collect();
                let mut sums: Option<S> = None;
                for e in inside.iter().rev() {
                    let acc = sums.get_or_insert_with(|| e.snap.emptied());
                    let (f, n) = self.decay.factors(e.decay);
                    acc.pool_in(&e.snap, &f[..n], true);
                }
                if let (Some(e), Some(snap)) = (inside.first(), sums) {
                    copy.front.push(Entry {
                        clock: e.clock,
                        stamp: e.stamp,
                        snap,
                        decay: self.decay,
                    });
                }
                !self.each_row()
            }
            Some(_) => {
                copy.open = self.open;
                true
            }
        };
        (copy, live)
    }

    /// The window as the last read left it, for a copy of the model
    /// ([`Self::cut_copy_at`]): empty where that read found it so, and
    /// `None` before the first row.
    pub fn cut_copy(&self) -> Option<(Self, bool)> {
        match self.oldest() {
            Some(at) => Some(self.cut_copy_at(at)),
            None => self.emptied.then(|| (self.bare(), false)),
        }
    }

    /// The oldest block after the front's, its place alone.
    fn oldest_after_front(&self) -> Option<Open> {
        self.back.front().map(|e| Open {
            clock: e.clock,
            stamp: e.stamp,
            bytes: 0,
        })
    }

    /// The window's settings and scalars, without its blocks.
    fn bare(&self) -> Self {
        Self {
            window: self.window,
            every: self.every,
            spacing: self.spacing,
            closed: self.closed,
            since: self.since,
            front: Stack::new(),
            back: Ring::new(),
            run: None,
            open: None,
            decay: self.decay,
            emptied: self.emptied,
            newest_learned: self.newest_learned,
            prefixes: None,
            rounding: None,
            was: None,
            room: None,
            limit: Limit::default(),
            next: None,
            version: Version::default(),
            closing: super::Kept::default(),
        }
    }

    /// Whether [`Self::learn`] at `now` would begin a block
    /// ([`Snapshots::takes`]).
    pub fn takes(&self, now: impl Into<Stamp>) -> bool {
        self.limit.over.is_none() && self.due(self.since.saturating_add(1), now.into())
    }

    /// Whether a read at `now` starts the live sums again, so that a model
    /// that holds rows back learns them first.
    pub fn reads_live_at(&self, now: Stamp) -> bool {
        let gone = |stamp| self.left(now, stamp);
        let front = || self.front.newest().is_none_or(|(_, stamp)| gone(stamp));
        if !self.each_row() {
            // They are the newest block's, the open one or, with none open,
            // the front's newest, which leaves last.
            return self.moves_at(now) && self.open.map_or_else(front, |o| gone(o.stamp));
        }
        self.moves_at(now) && front() && self.back.front().is_none_or(|e| gone(e.stamp))
    }

    /// Whether [`Self::learn`] of the next row, whose block counts `bytes`,
    /// may read the live sums or start them again ([`Self::reads_live_at`]).
    pub fn reads_live_next(&self, clock: f64, d_clock: f64, bytes: usize) -> bool {
        let now = self.next_at(clock, d_clock).stamp;
        self.reads_live_at(now)
            || self.thins(self.limit.held + bytes)
            || !self.each_row() && self.takes(now)
    }

    /// Bound the window's memory ([`WindowBudget`]), `None` for no bound.
    pub fn set_budget(&mut self, budget: Option<WindowBudget>, live: &mut impl Live<S>) {
        let held = self.bytes();
        if let Some(under) = budget.map(|b| b.bytes()) {
            let fitted = self.was.take().is_some_and(|was| was as f64 <= under);
            if fitted && held as f64 > under {
                self.room = Some(Room { under, bytes: held });
            }
            // A larger budget is no smaller room.
            self.room = self.room.filter(|r| under >= r.under);
        }
        self.limit = Limit {
            budget,
            over: None,
            held,
            room: self.room.map_or(0, |r| r.bytes),
        };
        if self.refuses(held) {
            self.limit.over = Some(held);
        } else if self.thins(held) && self.len() > 1 {
            self.thin(None, live);
        }
    }

    /// [`Snapshots::could_refuse`].
    pub fn could_refuse(&self, rows: usize, snapshot: usize) -> bool {
        self.limit.could_refuse(rows, snapshot)
    }

    /// [`Snapshots::could_outgrow`].
    pub fn could_outgrow(&self, rows: usize, now: usize, most: usize) -> Option<usize> {
        let grown = self.len().saturating_mul(most);
        if now >= most && self.limit.held >= grown {
            return None;
        }
        let limit = Limit {
            held: grown,
            ..self.limit.clone()
        };
        limit.could_refuse(rows, most).then_some(most)
    }

    /// A refusing budget's overrun ([`Snapshots::over_budget`]).
    pub fn over_budget(&self) -> Option<(usize, Cadence)> {
        self.limit.over.map(|bytes| (bytes, self.cadence()))
    }

    /// The bytes the budget counts of the window's blocks.
    pub fn bytes(&self) -> usize {
        self.front.footprint() + self.back.footprint() + self.open.map_or(0, |o| o.bytes)
    }

    /// Every sum held, decoded, with whether it may be a row alone: for a
    /// check of the whole window.
    pub fn iter(&self) -> impl Iterator<Item = (S, bool)> + '_ {
        self.front
            .entries()
            .map(|e| (e.snap, false))
            .chain(self.back.entries().map(|e| (e.snap, true)))
            .chain(self.run.iter().map(|(_, s)| (s.clone(), false)))
    }

    /// Every sum held handed to `edit`: a damaged state's window.
    #[cfg(test)]
    pub(crate) fn edit_each(&mut self, mut edit: impl FnMut(&mut S)) {
        self.edit_front(usize::MAX, |e, _| edit(&mut e.snap));
        let mut back = Vec::new();
        while let Some(mut e) = self.back.pop_back() {
            edit(&mut e.snap);
            back.push(e);
        }
        for e in back.into_iter().rev() {
            self.back.push_back(e);
        }
        if let Some((_, run)) = self.run.as_mut() {
            edit(run);
        }
    }

    /// The running product of the `which`-th decay as of the last learned
    /// row.
    pub(crate) fn product(&self, which: usize) -> Option<super::Product> {
        self.decay.get(which)
    }

    /// The snapshots of a state saved before the stacks, not yet converted
    /// ([`Self::convert`]).
    pub fn prefixes(&self) -> impl Iterator<Item = S> + '_ {
        self.prefixes
            .iter()
            .flat_map(|ring| ring.entries().map(|e| e.snap))
    }

    /// Those snapshots handed to `edit`: a state older still, made one of
    /// the last to keep them.
    pub(crate) fn edit_prefixes(&mut self, mut edit: impl FnMut(&mut S)) {
        let Some(ring) = self.prefixes.as_mut() else {
            return;
        };
        let mut edited = Ring::new();
        for mut e in ring.entries() {
            edit(&mut e.snap);
            edited.push_back(e);
        }
        **ring = edited;
    }

    /// Whether the window is of a state saved before the stacks, and waits
    /// for [`Self::convert`].
    pub fn is_of_prefixes(&self) -> bool {
        self.prefixes.is_some()
    }

    /// Make the ring of a state saved before the stacks, whose entries are
    /// each the model's sums before a row, the front: `suffix` gives the sums
    /// from that row on, as of the last learned row, from the entry's place,
    /// its sums and the factors that bring them there (`None` in a state
    /// older than the products). The rows are then all the front's, and the
    /// model's live sums start again. The newest entry comes first. `n` is the
    /// decays the model keeps.
    ///
    /// Each suffix is a difference of two sums over the whole stream, and
    /// holds their rounding. `suffix` raises its last argument, `bounds`
    /// numbers, to what that can come to in each moment it is asked of, times
    /// the weight, and a reader judges the moments it pools by the largest
    /// (`rounding`).
    pub fn convert(
        &mut self,
        n: usize,
        bounds: usize,
        mut suffix: impl FnMut(At, Option<[f64; 2]>, S, &mut [f64]) -> S,
    ) {
        let Some(mut ring) = self.prefixes.take() else {
            return;
        };
        let then = self.decay;
        if self.decay.len() != n {
            self.decay = Products::ones(n);
        }
        if self.emptied {
            return;
        }
        self.was = Some(ring.footprint());
        let mut of = vec![0.0; bounds];
        let last = ring.back_place().map(|(_, stamp)| stamp);
        while let Some(e) = ring.pop_back() {
            let f =
                (n > 0 && then.len() == n && e.decay.len() == n).then(|| then.factors(e.decay).0);
            let at = At {
                clock: e.clock,
                stamp: e.stamp,
            };
            let snap = suffix(at, f, e.snap, &mut of);
            self.front.put(e.clock, e.stamp, self.decay, &snap);
        }
        self.front.raise();
        self.rounding = last.filter(|_| of.iter().any(|b| *b > 0.0)).map(|last| {
            Box::new(Rounding {
                decay: self.decay,
                last,
                of,
            })
        });
        self.limit.held = self.bytes();
        self.version.0[1] += 1;
    }

    /// Whether the window's parts are ones a stream makes.
    pub fn is_whole(&self) -> bool {
        let stamps: Vec<Stamp> = self.places().map(|(_, s, _)| s).collect();
        self.prefixes.is_none()
            && stamps
                .windows(2)
                .all(|w| w[0].cmp_span(w[1], 0.0) != Ordering::Greater)
            && !(self.emptied && !self.is_empty())
            && if self.each_row() {
                self.run.is_none() && self.open.is_none()
            } else {
                self.run.is_some() != self.back.is_empty()
                    && (self.back.is_empty() || self.open.is_some())
            }
    }

    /// The window without its sums, for a caller that asks whether rows
    /// would take it past a refusing budget ([`WindowShadow`]).
    pub fn shadow(&self, clock: f64, snapshot: usize) -> WindowShadow {
        let mut places = Ring::new();
        for (clock, stamp, bytes) in self.places() {
            places.push_back(Entry {
                clock,
                stamp,
                snap: Bytes(bytes),
                decay: Products::default(),
            });
        }
        WindowShadow {
            clock,
            ring: Snapshots {
                window: self.window,
                every: self.every,
                spacing: self.spacing,
                closed: self.closed,
                since: self.since,
                ring: places,
                decay: Products::default(),
                limit: self.limit.clone(),
                next: None,
                emptied: self.emptied,
                newest_learned: self.newest_learned,
            },
            snapshot,
            settles: true,
        }
    }
}

/// The front's entries, then the back's, each decoded as it is written.
struct Entries<'a, S>(&'a Stack<S>, &'a Ring<S>);

impl<S: Aggregate + Serialize> Serialize for Entries<'_, S> {
    fn serialize<Z: serde::Serializer>(&self, z: Z) -> Result<Z::Ok, Z::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = z.serialize_seq(Some(self.0.len() + self.1.len()))?;
        for e in self.0.entries().chain(self.1.entries()) {
            seq.serialize_element(&e)?;
        }
        seq.end()
    }
}

/// How [`Stacks`] is written: the ring's fields as [`Snapshots`] writes them,
/// its entries the front's then the back's, and then `front`, how many of
/// them are the front's, which a state saved before the stacks lacks.
impl<S: Aggregate + Serialize> Serialize for Stacks<S> {
    fn serialize<Z: serde::Serializer>(&self, z: Z) -> Result<Z::Ok, Z::Error> {
        #[derive(Serialize)]
        #[serde(rename = "Snapshots", bound = "S: Aggregate + Serialize")]
        struct Wire<'a, S: Aggregate> {
            window: f64,
            every: usize,
            #[serde(with = "crate::humanfloat::f64_or_tag")]
            spacing: f64,
            closed: WindowClosed,
            since: usize,
            ring: Entries<'a, S>,
            decay: Products,
            emptied: bool,
            newest_learned: Option<Stamp>,
            front: usize,
            run: Option<(Products, &'a S)>,
            open: Option<Open>,
            #[serde(skip_serializing_if = "Option::is_none")]
            rounding: Option<&'a Rounding>,
            #[serde(skip_serializing_if = "Option::is_none")]
            room: Option<Room>,
        }
        Wire {
            window: self.window,
            every: self.every,
            spacing: self.spacing,
            closed: self.closed,
            since: self.since,
            ring: Entries(&self.front, &self.back),
            decay: self.decay,
            emptied: self.emptied,
            newest_learned: self.newest_learned,
            front: self.front.len(),
            run: self.run.as_ref().map(|(p, s)| (*p, s)),
            open: self.open,
            rounding: self.rounding.as_deref(),
            room: self.room,
        }
        .serialize(z)
    }
}

impl<'de, S: Aggregate + Deserialize<'de>> Deserialize<'de> for Stacks<S> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "Snapshots", bound = "S: Aggregate + Deserialize<'de>")]
        struct Wire<S: Aggregate> {
            window: f64,
            every: usize,
            #[serde(default = "super::no_spacing", with = "crate::humanfloat::f64_or_tag")]
            spacing: f64,
            closed: WindowClosed,
            since: usize,
            ring: Ring<S>,
            #[serde(default)]
            decay: Products,
            #[serde(default)]
            emptied: bool,
            #[serde(default)]
            newest_learned: Option<Stamp>,
            #[serde(default)]
            front: Option<usize>,
            #[serde(default)]
            run: Option<(Products, S)>,
            #[serde(default)]
            open: Option<Open>,
            #[serde(default)]
            rounding: Option<Box<Rounding>>,
            #[serde(default)]
            room: Option<Room>,
        }
        let w = Wire::<S>::deserialize(d)?;
        let (mut front, mut back, mut prefixes) = (Stack::new(), Ring::new(), None);
        match w.front {
            None => prefixes = Some(Box::new(w.ring)),
            Some(n) if n > w.ring.len() => {
                return Err(serde::de::Error::custom(format!(
                    "a window whose older part has {n} of its {} entries",
                    w.ring.len()
                )));
            }
            Some(n) => {
                let mut ring = w.ring;
                let mut newer = Vec::with_capacity(ring.len() - n);
                while ring.len() > n {
                    newer.extend(ring.pop_back());
                }
                while let Some(e) = ring.pop_back() {
                    front.put(e.clock, e.stamp, e.decay, &e.snap);
                }
                front.raise();
                for e in newer.into_iter().rev() {
                    back.push_back(e);
                }
            }
        }
        let mut out = Self {
            window: w.window,
            every: w.every,
            spacing: w.spacing,
            closed: w.closed,
            since: w.since,
            front,
            back,
            run: w.run,
            open: w.open,
            decay: w.decay,
            emptied: w.emptied,
            newest_learned: w.newest_learned,
            prefixes,
            rounding: w.rounding,
            was: None,
            room: w.room,
            limit: Limit::default(),
            next: None,
            version: Version::default(),
            closing: super::Kept::default(),
        };
        out.limit.held = out.bytes();
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
