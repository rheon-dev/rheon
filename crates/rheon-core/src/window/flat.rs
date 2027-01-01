//! A window's snapshots laid out flat: the numbers of every snapshot but the
//! boundary in a few large blocks of words, and the boundary alone held as the
//! struct the model reads.
//!
//! **Why.** A snapshot as a struct of its own vectors cost several times the
//! numbers it holds: an `ewridge` snapshot of three features and one target
//! holds 47 numbers, 376 bytes, which is what `window_budget` counts, in 18
//! vectors, each allocated on its own and rounded up to the allocator's size
//! class, beside 424 bytes of the struct itself inside the ring and the ring's
//! spare room -- about 2.6 KB a snapshot in a running process, so a ring the
//! budget let reach 256 MiB held about 1.8 GB. Only the boundary, the oldest
//! snapshot, is ever read on a row; every other one waits to become it. So
//! every snapshot after the boundary is written as its numbers alone
//! ([`Pack`]), one after another into blocks of words, and its structure --
//! each vector's length, whether each optional part is there -- once for a
//! run of snapshots that share it ([`Shape`]). A snapshot then costs its
//! numbers, its place in the window (its clock, its stamp and its running
//! products, six words or so), and its share of the blocks' spare room, at
//! most about a sixteenth. A co-moment matrix is written as its lower
//! triangle, the only part any reader reads, so a wide snapshot holds about
//! half of what the budget counts of it (the budget counts the whole `k²`
//! storage, as it always has).
//!
//! **A model offers its snapshot as a view** ([`Offer`]) where copying it
//! first would cost more than writing it: `ew_cov`'s co-moments, `marginal`'s
//! pairs and the bank's residual spread are written straight from the
//! model's accumulators into the block, with no vector allocated, and only a
//! ring's first snapshot, its boundary, is formed as the struct.
//!
//! **A snapshot is a few runs of numbers, each one copy.** The blocks hold
//! doubles, so a model's vector is written into them, and read back out, by
//! one copy each; a count or a stamp's integer goes in as the double of the
//! same bits and comes out as them, and nothing ever computes with it. A
//! co-moment matrix is its packed lower triangle in the model as in the ring
//! ([`crate::LowerTriangle`]), so it too is one run, where the triangle of a
//! square storage was a run a row (measured on arm64, 2026-11-09, a windowed
//! `ew_cov` and its ring alone: at `k = 4` about 2,590 instructions and 59
//! ns a row before, 2,000 and 51 after). The structure costs nothing
//! while it holds: a snapshot is written against the shape of the run before
//! it, its dimensions checked as they come and written out only from the
//! first that differs; and while the next snapshot is of the boundary's own
//! run, it is decoded over the boundary by its numbers alone
//! ([`Pack::refill`]), every length and form taken from the boundary.
//!
//! **Nothing a model reads changes.** The boundary is held decoded, as the
//! struct it was, so [`super::Snapshots::cut`] hands out a reference, as it
//! did; when the boundary leaves the window the next snapshot is decoded into
//! its place, reusing its vectors. A snapshot decodes to the bits it was
//! written with, and the budget counts each one as it always did, by the
//! snapshot's own [`super::Footprint`] (a view by the same count), taken
//! before it was written, so a budget thins or refuses at the same row. The
//! saved state is the ring written snapshot by snapshot, as before.

use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use super::stacks::Aggregate;
use super::{Entry, Footprint, Product, Products};
use crate::Stamp;

/// Where [`Pack::pack`] writes a snapshot: its numbers as they are, its
/// counts and other words as the doubles of the same bits, and its
/// structure -- lengths and which optional parts are there -- as dimensions.
/// A run of numbers is one copy into the doubles; a word goes through
/// [`f64::from_bits`] and comes back through [`f64::to_bits`], which move
/// no bit, and the doubles are only ever copied, never computed with.
///
/// A ring writes a snapshot against the shape of the one before it: each
/// dimension is checked against that shape's as it comes, and the
/// dimensions are written out only from the first that differs, so a
/// snapshot of its run's shape writes none.
#[derive(Debug, Default)]
pub struct Packer<'a> {
    pub(crate) words: Vec<f64>,
    /// The dimensions written, from the first that is not the expected
    /// shape's on: all of them where there is no expected shape.
    pub(crate) dims: Vec<usize>,
    /// The expected shape's dimensions, and how many have been met.
    expect: &'a [usize],
    met: usize,
    /// Whether every dimension so far is the expected shape's.
    same: bool,
}

impl Packer<'_> {
    /// One number, as its bits.
    #[inline]
    pub fn f64(&mut self, v: f64) {
        self.words.push(v);
    }

    /// One count, or any other 64-bit word.
    #[inline]
    pub fn word(&mut self, w: u64) {
        self.words.push(f64::from_bits(w));
    }

    /// A few words at once: one check of the room for all of them.
    #[inline]
    pub fn array<const N: usize>(&mut self, w: [u64; N]) {
        self.words.extend_from_slice(&w.map(f64::from_bits));
    }

    /// Numbers, in one copy.
    #[inline]
    pub fn f64s(&mut self, v: &[f64]) {
        self.words.extend_from_slice(v);
    }

    /// A length, or which form a part takes.
    #[inline]
    pub fn dim(&mut self, d: usize) {
        if self.same {
            if self.expect.get(self.met) == Some(&d) {
                self.met += 1;
                return;
            }
            self.same = false;
            self.dims.extend_from_slice(&self.expect[..self.met]);
        }
        self.dims.push(d);
    }

    /// The dimensions written: `None` where they were the expected shape's
    /// to the last.
    fn written(self) -> (Vec<f64>, Option<Vec<usize>>) {
        let same = self.same && self.met == self.expect.len();
        (self.words, (!same).then_some(self.dims))
    }
}

/// What [`Pack::unpack`] reads a snapshot from, in the order it was written.
#[derive(Debug)]
pub struct Unpacker<'a> {
    words: &'a [f64],
    dims: &'a [usize],
}

impl<'a> Unpacker<'a> {
    /// The next word.
    #[inline]
    pub fn word(&mut self) -> u64 {
        self.f64().to_bits()
    }

    /// The next number.
    #[inline]
    pub fn f64(&mut self) -> f64 {
        let (w, rest) = self
            .words
            .split_first()
            .expect("a snapshot reads the words it was written with");
        self.words = rest;
        *w
    }

    /// The next `N` words, split off once, not a word at a time.
    #[inline]
    pub fn array<const N: usize>(&mut self) -> [u64; N] {
        let (w, rest) = self
            .words
            .split_first_chunk::<N>()
            .expect("a snapshot reads the words it was written with");
        self.words = rest;
        w.map(f64::to_bits)
    }

    /// The next `n` numbers, as they were written.
    #[inline]
    pub fn words(&mut self, n: usize) -> &'a [f64] {
        let (w, rest) = self.words.split_at(n);
        self.words = rest;
        w
    }

    /// The next dimension.
    #[inline]
    pub fn dim(&mut self) -> usize {
        let (d, rest) = self
            .dims
            .split_first()
            .expect("a snapshot reads the dimensions it was written with");
        self.dims = rest;
        *d
    }
}

/// The words and the dimensions a snapshot is written as.
#[cfg(test)]
pub(crate) fn words_of(s: &impl Pack) -> (Vec<f64>, Vec<usize>) {
    let mut out = Packer::default();
    s.pack(&mut out);
    (out.words, out.dims)
}

/// A snapshot written as words and read back to the same bits: what a window's
/// ring holds of every snapshot but its boundary (the module docs). `unpack`
/// reads exactly what `pack` wrote, in the same order; `unpack_into` reads it
/// into a value already there, reusing its vectors. A struct whose fields all
/// pack is written field by field with [`crate::pack_fields`].
pub trait Pack: Sized {
    fn pack(&self, out: &mut Packer);

    fn unpack(from: &mut Unpacker<'_>) -> Self;

    #[inline]
    fn unpack_into(&mut self, from: &mut Unpacker<'_>) {
        *self = Self::unpack(from);
    }

    /// [`Self::unpack_into`] of a snapshot written in the shape `self` has
    /// -- every length and form as `self`'s -- reading its numbers alone, no
    /// dimension: what a ring decodes its boundary with while the next
    /// snapshot is of the same run.
    fn refill(&mut self, from: &mut Unpacker<'_>);

    /// Whether [`Self::refill_counts`] reads less than [`Self::refill`].
    const COUNTS: bool = false;

    /// [`Self::refill`] of the weights, the squares and the counts alone,
    /// with what else a row reads of a window's older rows where it solves
    /// nothing. The rest of `self` is then not to be read: NaN in a debug
    /// build ([`pass`]), so a test that reads it fails.
    fn refill_counts(&mut self, from: &mut Unpacker<'_>) {
        self.refill(from);
    }

    /// [`Self::refill`] of every item of a slice.
    #[doc(hidden)]
    #[inline]
    fn refill_all(items: &mut [Self], from: &mut Unpacker<'_>) {
        for x in items {
            x.refill(from);
        }
    }

    /// Every item of a slice, after its length: one at a time, unless the
    /// item writes a slice faster whole.
    #[doc(hidden)]
    #[inline]
    fn pack_all(items: &[Self], out: &mut Packer) {
        for x in items {
            x.pack(out);
        }
    }

    /// `n` items into `items`, reusing the ones there.
    #[doc(hidden)]
    #[inline]
    fn unpack_all_into(items: &mut Vec<Self>, n: usize, from: &mut Unpacker<'_>) {
        items.truncate(n);
        for x in items.iter_mut() {
            x.unpack_into(from);
        }
        while items.len() < n {
            items.push(Self::unpack(from));
        }
    }
}

/// Pass over the words of `v`, which [`Pack::refill_counts`] leaves.
#[inline]
pub(crate) fn pass(v: &mut [f64], from: &mut Unpacker<'_>) {
    from.words(v.len());
    if cfg!(debug_assertions) {
        v.fill(f64::NAN);
    }
}

/// A snapshot as a model offers it to its ring: the snapshot itself, or a
/// view that writes the same words straight from the model's accumulators,
/// so the copy the ring keeps is the only one made. `bytes` is what the
/// budget counts of the snapshot it forms, and `write` writes what
/// [`Pack::pack`] of it would; `into_snapshot` forms it, for a ring that
/// holds none, whose first snapshot is its boundary. Debug builds check
/// every view's words, shape and bytes against the snapshot it forms.
pub trait Offer<S>: Clone {
    /// Whether this is a view, which debug builds check.
    const VIEW: bool = true;

    fn bytes(&self) -> usize;

    fn write(&self, out: &mut Packer);

    fn into_snapshot(self) -> S;
}

impl<S: Pack + super::Footprint + Clone> Offer<S> for S {
    const VIEW: bool = false;

    #[inline]
    fn bytes(&self) -> usize {
        self.footprint()
    }

    #[inline]
    fn write(&self, out: &mut Packer) {
        self.pack(out);
    }

    #[inline]
    fn into_snapshot(self) -> S {
        self
    }
}

/// `Clone` for a struct, field by field, with a `clone_from` that clones each
/// field from the source's into the destination's, so a value cloned into one
/// of its shape keeps every allocation the two share a size for (PLAN 688's
/// cost: a read's copy of a model made over the last one). Every field must
/// be named: the struct is taken apart whole in both, so a field added to it
/// and not here does not compile.
#[macro_export]
macro_rules! clone_fields {
    ($t:ident $(<$($g:ident),+>)? { $($f:ident),* $(,)? }) => {
        impl$(<$($g: Clone),+>)? Clone for $t$(<$($g),+>)? {
            #[inline]
            fn clone(&self) -> Self {
                let $t { $($f),* } = self;
                $t { $($f: Clone::clone($f)),* }
            }

            #[inline]
            fn clone_from(&mut self, source: &Self) {
                let $t { $($f),* } = self;
                $( Clone::clone_from($f, &source.$f); )*
            }
        }
    };
}

/// [`Pack`] for a struct, field by field in the order named: every field must
/// be named, since the struct is taken apart and built again whole. What
/// follows the fields goes into the impl as it stands: a
/// [`Pack::refill_counts`](crate::Pack::refill_counts) of its own.
#[macro_export]
macro_rules! pack_fields {
    ($t:ident { $($f:ident),* $(,)? } $($own:tt)*) => {
        impl $crate::Pack for $t {
            #[inline]
            fn pack(&self, out: &mut $crate::Packer) {
                let $t { $($f),* } = self;
                $( $crate::Pack::pack($f, out); )*
            }

            #[inline]
            fn unpack(from: &mut $crate::Unpacker<'_>) -> Self {
                $( let $f = $crate::Pack::unpack(from); )*
                $t { $($f),* }
            }

            #[inline]
            fn unpack_into(&mut self, from: &mut $crate::Unpacker<'_>) {
                let $t { $($f),* } = self;
                $( $crate::Pack::unpack_into($f, from); )*
            }

            #[inline]
            fn refill(&mut self, from: &mut $crate::Unpacker<'_>) {
                let $t { $($f),* } = self;
                $( $crate::Pack::refill($f, from); )*
            }

            $($own)*
        }
    };
}

impl Pack for f64 {
    #[inline]
    fn pack(&self, out: &mut Packer) {
        out.f64(*self);
    }

    #[inline]
    fn unpack(from: &mut Unpacker<'_>) -> Self {
        from.f64()
    }

    #[inline]
    fn refill(&mut self, from: &mut Unpacker<'_>) {
        *self = from.f64();
    }

    #[inline]
    fn refill_all(items: &mut [Self], from: &mut Unpacker<'_>) {
        items.copy_from_slice(from.words(items.len()));
    }

    #[inline]
    fn pack_all(items: &[Self], out: &mut Packer) {
        out.f64s(items);
    }

    #[inline]
    fn unpack_all_into(items: &mut Vec<Self>, n: usize, from: &mut Unpacker<'_>) {
        let words = from.words(n);
        if items.len() == n {
            items.copy_from_slice(words);
        } else {
            items.clear();
            items.extend_from_slice(words);
        }
    }
}

impl Pack for u64 {
    #[inline]
    fn pack(&self, out: &mut Packer) {
        out.word(*self);
    }

    #[inline]
    fn unpack(from: &mut Unpacker<'_>) -> Self {
        from.word()
    }

    #[inline]
    fn refill(&mut self, from: &mut Unpacker<'_>) {
        *self = from.word();
    }

    #[inline]
    fn pack_all(items: &[Self], out: &mut Packer) {
        out.words.extend(items.iter().map(|&w| f64::from_bits(w)));
    }

    #[inline]
    fn unpack_all_into(items: &mut Vec<Self>, n: usize, from: &mut Unpacker<'_>) {
        let words = from.words(n);
        if items.len() == n {
            for (x, w) in items.iter_mut().zip(words) {
                *x = w.to_bits();
            }
        } else {
            items.clear();
            items.extend(words.iter().map(|w| w.to_bits()));
        }
    }
}

impl Pack for usize {
    #[inline]
    fn pack(&self, out: &mut Packer) {
        out.word(*self as u64);
    }

    #[inline]
    fn unpack(from: &mut Unpacker<'_>) -> Self {
        from.word() as usize
    }

    #[inline]
    fn refill(&mut self, from: &mut Unpacker<'_>) {
        *self = from.word() as usize;
    }
}

impl<T: Pack> Pack for Vec<T> {
    #[inline]
    fn pack(&self, out: &mut Packer) {
        out.dim(self.len());
        T::pack_all(self, out);
    }

    #[inline]
    fn unpack(from: &mut Unpacker<'_>) -> Self {
        let n = from.dim();
        let mut v = Vec::with_capacity(n);
        T::unpack_all_into(&mut v, n, from);
        v
    }

    #[inline]
    fn unpack_into(&mut self, from: &mut Unpacker<'_>) {
        let n = from.dim();
        T::unpack_all_into(self, n, from);
    }

    #[inline]
    fn refill(&mut self, from: &mut Unpacker<'_>) {
        T::refill_all(self, from);
    }
}

impl<T: Pack> Pack for Option<T> {
    #[inline]
    fn pack(&self, out: &mut Packer) {
        match self {
            None => out.dim(0),
            Some(v) => {
                out.dim(1);
                v.pack(out);
            }
        }
    }

    #[inline]
    fn unpack(from: &mut Unpacker<'_>) -> Self {
        (from.dim() == 1).then(|| T::unpack(from))
    }

    #[inline]
    fn unpack_into(&mut self, from: &mut Unpacker<'_>) {
        match (self.as_mut(), from.dim()) {
            (Some(v), 1) => v.unpack_into(from),
            (_, 1) => *self = Some(T::unpack(from)),
            _ => *self = None,
        }
    }

    #[inline]
    fn refill(&mut self, from: &mut Unpacker<'_>) {
        if let Some(v) = self {
            v.refill(from);
        }
    }
}

/// The `i128` whose low and high halves are `lo` and `hi`: a stamp's
/// integer, written as two words.
#[inline]
fn i128_of(lo: u64, hi: u64) -> i128 {
    (u128::from(lo) | (u128::from(hi) << 64)) as i128
}

impl Pack for Stamp {
    #[inline]
    fn pack(&self, out: &mut Packer) {
        match *self {
            Stamp::Ns(ns) => {
                out.dim(0);
                out.array([ns as u64, (ns >> 64) as u64]);
            }
            Stamp::Raw(raw, removed) => {
                out.dim(1);
                out.array([raw.to_bits(), removed.to_bits()]);
            }
            Stamp::Int(whole, frac) => {
                out.dim(2);
                out.array([whole as u64, (whole >> 64) as u64, frac.to_bits()]);
            }
        }
    }

    #[inline]
    fn unpack(from: &mut Unpacker<'_>) -> Self {
        match from.dim() {
            0 => {
                let [lo, hi] = from.array();
                Stamp::Ns(i128_of(lo, hi))
            }
            1 => {
                let [raw, removed] = from.array();
                Stamp::Raw(f64::from_bits(raw), f64::from_bits(removed))
            }
            _ => {
                let [lo, hi, frac] = from.array();
                Stamp::Int(i128_of(lo, hi), f64::from_bits(frac))
            }
        }
    }

    #[inline]
    fn refill(&mut self, from: &mut Unpacker<'_>) {
        *self = match *self {
            Stamp::Ns(_) => {
                let [lo, hi] = from.array();
                Stamp::Ns(i128_of(lo, hi))
            }
            Stamp::Raw(..) => {
                let [raw, removed] = from.array();
                Stamp::Raw(f64::from_bits(raw), f64::from_bits(removed))
            }
            Stamp::Int(..) => {
                let [lo, hi, frac] = from.array();
                Stamp::Int(i128_of(lo, hi), f64::from_bits(frac))
            }
        };
    }
}

impl Pack for Products {
    #[inline]
    fn pack(&self, out: &mut Packer) {
        out.dim(self.len());
        let [a, b] = self.p;
        match self.len() {
            0 => {}
            1 => out.array([a.0.to_bits(), a.1 as u64]),
            _ => out.array([a.0.to_bits(), a.1 as u64, b.0.to_bits(), b.1 as u64]),
        }
    }

    #[inline]
    fn unpack(from: &mut Unpacker<'_>) -> Self {
        let n = from.dim();
        let mut out = Products::ones(n);
        Self::read(&mut out, n, from);
        out
    }

    #[inline]
    fn refill(&mut self, from: &mut Unpacker<'_>) {
        Self::read(self, self.len(), from);
    }
}

impl Products {
    /// The first `n` products from `from`.
    #[inline]
    fn read(&mut self, n: usize, from: &mut Unpacker<'_>) {
        let (pairs, _) = from.words(2 * n).as_chunks::<2>();
        for (p, &[m, k]) in self.p[..n].iter_mut().zip(pairs) {
            *p = Product(m, k.to_bits() as i64);
        }
    }
}

/// A snapshot with its place: the model's clock, the stamp, the running
/// products, then the snapshot.
#[cfg(test)]
fn pack_entry<S: Pack>(e: &Entry<S>, out: &mut Packer) {
    out.f64(e.clock);
    e.stamp.pack(out);
    e.decay.pack(out);
    e.snap.pack(out);
}

#[inline]
fn unpack_entry<S: Pack>(from: &mut Unpacker<'_>) -> Entry<S> {
    let clock = from.f64();
    let stamp = Stamp::unpack(from);
    let decay = Products::unpack(from);
    Entry {
        clock,
        stamp,
        snap: S::unpack(from),
        decay,
    }
}

#[inline]
fn unpack_entry_into<S: Pack>(e: &mut Entry<S>, from: &mut Unpacker<'_>) {
    e.clock = from.f64();
    e.stamp = Stamp::unpack(from);
    e.decay = Products::unpack(from);
    e.snap.unpack_into(from);
}

/// [`unpack_entry_into`] of a snapshot of `e`'s shape ([`Pack::refill`]).
#[inline]
fn refill_entry<S: Pack>(e: &mut Entry<S>, from: &mut Unpacker<'_>) {
    e.clock = from.f64();
    e.stamp.refill(from);
    e.decay.refill(from);
    e.snap.refill(from);
}

/// The structure a run of written snapshots shares, and what each one of
/// them holds: its words, and the bytes the budget counts of it.
#[derive(Debug, Clone, PartialEq)]
struct Shape {
    dims: Box<[usize]>,
    words: usize,
    footprint: usize,
}

/// Snapshots in a row that share one shape.
#[derive(Debug, Clone)]
struct Run {
    shape: Shape,
    count: usize,
}

/// Words as their bits: two writes compared to the bit, NaNs among them.
fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The fewest words a block is made with.
const MIN_BLOCK: usize = 32;

/// A window's snapshots, oldest first: the oldest held as the struct a model
/// reads, every other one as words (the module docs).
#[derive(Clone)]
pub(super) struct Ring<S> {
    /// The oldest snapshot, the window's boundary; `None` only in an empty
    /// ring.
    front: Option<Entry<S>>,
    /// The later snapshots' shapes, oldest first, a run of snapshots of one
    /// shape at a time.
    runs: VecDeque<Run>,
    /// The later snapshots.
    later: usize,
    /// The later snapshots' words, oldest first, one after another. A
    /// snapshot never spans two blocks, and a block is never grown: one that
    /// lacks the room for the next is followed by a new one.
    blocks: VecDeque<Vec<f64>>,
    /// The words of the first block already read back.
    head: usize,
    /// The words the later snapshots hold, which sizes a new block.
    words: usize,
    /// The newest snapshot's clock and stamp, which every offered row is
    /// placed against: kept, so a row reads no snapshot back for them.
    newest: Option<(f64, Stamp)>,
    /// Whether the boundary was decoded from a snapshot of the oldest run
    /// of later ones, and so has their shape: the next is then decoded
    /// over it by its numbers alone ([`Pack::refill`]).
    shaped: bool,
}

/// The later snapshots' shapes and words, oldest first.
fn records<'a>(
    runs: &'a VecDeque<Run>,
    blocks: &'a VecDeque<Vec<f64>>,
    head: usize,
) -> impl Iterator<Item = (&'a Shape, &'a [f64])> + 'a {
    let (mut b, mut at) = (0, head);
    runs.iter()
        .flat_map(|run| std::iter::repeat_n(&run.shape, run.count))
        .map(move |shape| {
            while at == blocks[b].len() {
                b += 1;
                at = 0;
            }
            let rec = &blocks[b][at..at + shape.words];
            at += shape.words;
            (shape, rec)
        })
}

/// Whether two shapes' dimensions are the same: compared in place, as a
/// handful of words, where `==` called the library's `memcmp`.
#[inline]
fn same(a: &[usize], b: &[usize]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y)
}

impl<S> Ring<S> {
    pub(super) fn new() -> Self {
        Self {
            front: None,
            runs: VecDeque::new(),
            later: 0,
            blocks: VecDeque::new(),
            head: 0,
            words: 0,
            newest: None,
            shaped: false,
        }
    }

    pub(super) fn len(&self) -> usize {
        usize::from(self.front.is_some()) + self.later
    }

    pub(super) fn is_empty(&self) -> bool {
        self.front.is_none()
    }

    /// The oldest snapshot.
    pub(super) fn front(&self) -> Option<&Entry<S>> {
        self.front.as_ref()
    }

    /// Hold `e` alone, as [`Self::new`] then [`Self::push_back`] of a clone
    /// of it would, the boundary held cloned over this one's.
    pub(super) fn hold_only(&mut self, e: &Entry<S>)
    where
        S: Clone,
    {
        let Ring {
            front,
            runs,
            later,
            blocks,
            head,
            words,
            newest,
            shaped,
        } = self;
        runs.clear();
        *later = 0;
        blocks.clear();
        *head = 0;
        *words = 0;
        *newest = Some((e.clock, e.stamp));
        *shaped = false;
        match front {
            Some(f) => f.clone_from(e),
            None => *front = Some(e.clone()),
        }
    }

    /// A newest block with room for `n` more words: the one there, or a
    /// new one after it.
    fn room(&mut self, n: usize) {
        let fits = self
            .blocks
            .back()
            .is_some_and(|b| b.capacity() - b.len() >= n);
        if !fits {
            let cap = (4 * n).max(self.words / 16).max(MIN_BLOCK);
            self.blocks.push_back(Vec::with_capacity(cap));
        }
    }

    /// Copy one written snapshot, of `dims` and counted at `footprint`, to
    /// the end of the blocks.
    fn put(&mut self, dims: &[usize], footprint: usize, rec: &[f64]) {
        let n = rec.len();
        self.room(n);
        if let Some(b) = self.blocks.back_mut() {
            b.extend_from_slice(rec);
        }
        self.record(dims, footprint, n);
    }

    /// Count a snapshot of `n` words just written at the end of the blocks
    /// in the newest run's shape.
    fn record_same(&mut self, footprint: usize, n: usize) {
        match self.runs.back_mut() {
            Some(run) if run.shape.footprint == footprint && run.shape.words == n => {
                self.words += n;
                self.later += 1;
                run.count += 1;
            }
            Some(run) => {
                let dims = run.shape.dims.clone();
                self.record(&dims, footprint, n);
            }
            None => self.record(&[], footprint, n),
        }
    }

    /// Count a snapshot of `n` words just written at the end of the blocks.
    fn record(&mut self, dims: &[usize], footprint: usize, n: usize) {
        self.words += n;
        self.later += 1;
        match self.runs.back_mut() {
            Some(run) if run.shape.footprint == footprint && same(&run.shape.dims, dims) => {
                run.count += 1;
            }
            _ => self.runs.push_back(Run {
                shape: Shape {
                    dims: dims.into(),
                    words: n,
                    footprint,
                },
                count: 1,
            }),
        }
    }
}

impl<S: Pack + Footprint + Clone> Ring<S> {
    /// Append a snapshot: the boundary itself in an empty ring, written as
    /// words otherwise.
    pub(super) fn push_back(&mut self, e: Entry<S>) {
        self.push_offer(e.clock, e.stamp, e.decay, e.snap);
    }

    /// Append the snapshot `snap` forms, at its place: the boundary itself
    /// in an empty ring, written as words otherwise.
    pub(super) fn push_offer<V: Offer<S>>(
        &mut self,
        clock: f64,
        stamp: Stamp,
        decay: Products,
        snap: V,
    ) {
        self.newest = Some((clock, stamp));
        if self.front.is_none() {
            self.front = Some(Entry {
                clock,
                stamp,
                snap: snap.into_snapshot(),
                decay,
            });
            self.shaped = false;
            return;
        }
        // Written straight into the newest block where the newest run's
        // size fits, as it does while the shape holds; a snapshot that
        // turns out longer than the room is moved to a block of its own.
        let expect = self.runs.back().map_or(0, |r| r.shape.words);
        self.room(expect);
        let footprint = snap.bytes();
        let block = self
            .blocks
            .back_mut()
            .map(std::mem::take)
            .unwrap_or_default();
        let (at, cap) = (block.len(), block.capacity());
        let shape = self.runs.back().map(|r| &*r.shape.dims);
        let mut p = Packer {
            words: block,
            dims: Vec::new(),
            expect: shape.unwrap_or_default(),
            met: 0,
            same: shape.is_some(),
        };
        p.f64(clock);
        stamp.pack(&mut p);
        decay.pack(&mut p);
        snap.write(&mut p);
        let (mut block, dims) = p.written();
        if V::VIEW && cfg!(debug_assertions) {
            // A view writes what the snapshot it forms writes, and is
            // counted as it is: checked wherever the tests run.
            let mut own = Packer::default();
            own.f64(clock);
            stamp.pack(&mut own);
            decay.pack(&mut own);
            let owned = snap.clone().into_snapshot();
            owned.pack(&mut own);
            assert_eq!(
                bits(&own.words),
                bits(&block[at..]),
                "a view writes its snapshot's words"
            );
            let written = dims.as_deref().or(shape).unwrap_or_default();
            assert_eq!(own.dims, written, "a view writes its snapshot's shape");
            assert_eq!(
                owned.footprint(),
                footprint,
                "a view counts its snapshot's bytes"
            );
        }
        let n = block.len() - at;
        let rec = (block.len() > cap).then(|| {
            let rec = block.split_off(at);
            block.shrink_to(cap);
            rec
        });
        if let Some(b) = self.blocks.back_mut() {
            *b = block;
        }
        match (rec, dims) {
            (Some(rec), Some(dims)) => self.put(&dims, footprint, &rec),
            (Some(rec), None) => {
                let dims = self.runs.back().map(|r| r.shape.dims.clone());
                self.put(dims.as_deref().unwrap_or_default(), footprint, &rec);
            }
            (None, Some(dims)) => self.record(&dims, footprint, n),
            (None, None) => self.record_same(footprint, n),
        }
    }

    /// Append a written snapshot, decoded if it is to be the boundary.
    fn push_record(&mut self, shape: &Shape, rec: &[f64]) {
        if self.front.is_none() {
            let e: Entry<S> = unpack_entry(&mut Unpacker {
                words: rec,
                dims: &shape.dims,
            });
            self.newest = Some((e.clock, e.stamp));
            self.front = Some(e);
            self.shaped = false;
        } else {
            let mut from = Unpacker {
                words: rec,
                dims: &shape.dims,
            };
            let clock = from.f64();
            self.newest = Some((clock, Stamp::unpack(&mut from)));
            self.put(&shape.dims, shape.footprint, rec);
        }
    }

    /// Drop the boundary, and decode the next snapshot into its place:
    /// the bytes the budget counted of the one dropped.
    pub(super) fn pop_front(&mut self) -> Option<usize> {
        let front = self.front.as_mut()?;
        let footprint = front.snap.footprint();
        let Some(run) = self.runs.front_mut() else {
            self.front = None;
            self.newest = None;
            return Some(footprint);
        };
        while self.head == self.blocks[0].len() {
            self.blocks.pop_front();
            self.head = 0;
        }
        let n = run.shape.words;
        let mut from = Unpacker {
            words: &self.blocks[0][self.head..self.head + n],
            dims: &run.shape.dims,
        };
        if self.shaped {
            refill_entry(front, &mut from);
        } else {
            unpack_entry_into(front, &mut from);
        }
        run.count -= 1;
        self.shaped = run.count > 0;
        if run.count == 0 {
            self.runs.pop_front();
        }
        self.later -= 1;
        self.head += n;
        self.words -= n;
        if self.later == 0 {
            // Keep the newest block, empty, for the next snapshot.
            while self.blocks.len() > 1 {
                self.blocks.pop_front();
            }
            self.blocks[0].clear();
            self.head = 0;
        }
        Some(footprint)
    }

    /// Take the newest snapshot out, decoded (PLAN 670: a late row's
    /// snapshots are rewritten from the newest back): the ring's other
    /// snapshots stay as they were, and the one before it is the newest.
    pub(super) fn pop_back(&mut self) -> Option<Entry<S>> {
        if self.later == 0 {
            let e = self.front.take()?;
            self.newest = None;
            self.shaped = false;
            return Some(e);
        }
        while self.blocks.back().is_some_and(Vec::is_empty) && self.blocks.len() > 1 {
            self.blocks.pop_back();
        }
        let run = self.runs.back_mut().expect("a later snapshot has a run");
        let n = run.shape.words;
        let block = self
            .blocks
            .back_mut()
            .expect("a later snapshot has a block");
        let start = block.len() - n;
        let e: Entry<S> = unpack_entry(&mut Unpacker {
            words: &block[start..],
            dims: &run.shape.dims,
        });
        block.truncate(start);
        run.count -= 1;
        if run.count == 0 {
            self.runs.pop_back();
        }
        self.later -= 1;
        self.words -= n;
        if self.later == 0 {
            while self.blocks.len() > 1 {
                self.blocks.pop_front();
            }
            if let Some(b) = self.blocks.front_mut() {
                b.clear();
            }
            self.head = 0;
            self.shaped = false;
            self.newest = self.front.as_ref().map(|f| (f.clock, f.stamp));
        } else {
            if self.runs.is_empty() {
                self.shaped = false;
            }
            while self.blocks.back().is_some_and(Vec::is_empty) && self.blocks.len() > 1 {
                self.blocks.pop_back();
            }
            let run = self.runs.back().expect("a later snapshot has a run");
            let block = self.blocks.back().expect("a later snapshot has a block");
            let mut from = Unpacker {
                words: &block[block.len() - run.shape.words..],
                dims: &run.shape.dims,
            };
            let clock = from.f64();
            self.newest = Some((clock, Stamp::unpack(&mut from)));
        }
        Some(e)
    }

    /// The newest snapshot's clock and stamp.
    #[inline]
    pub(super) fn back_place(&self) -> Option<(f64, Stamp)> {
        self.newest
    }

    /// The bytes the budget counts of every snapshot.
    pub(super) fn footprint(&self) -> usize {
        self.front.as_ref().map_or(0, |e| e.snap.footprint())
            + self
                .runs
                .iter()
                .map(|r| r.shape.footprint * r.count)
                .sum::<usize>()
    }

    /// Each snapshot's clock, stamp and counted bytes, oldest first, none
    /// of them decoded.
    pub(super) fn places(&self) -> impl Iterator<Item = (f64, Stamp, usize)> + '_ {
        let front = self
            .front
            .as_ref()
            .map(|e| (e.clock, e.stamp, e.snap.footprint()));
        front.into_iter().chain(
            records(&self.runs, &self.blocks, self.head).map(|(shape, rec)| {
                let mut from = Unpacker {
                    words: rec,
                    dims: &shape.dims,
                };
                let clock = from.f64();
                (clock, Stamp::unpack(&mut from), shape.footprint)
            }),
        )
    }

    /// Keep the newest snapshot and every second one before it.
    pub(super) fn keep_alternate(&mut self) {
        let n = self.len();
        let keep = |i: usize| (n - 1 - i).is_multiple_of(2);
        let old = std::mem::replace(self, Ring::new());
        if keep(0) {
            self.newest = old.front.as_ref().map(|e| (e.clock, e.stamp));
            self.front = old.front;
        }
        for (i, (shape, rec)) in records(&old.runs, &old.blocks, old.head).enumerate() {
            if keep(i + 1) {
                self.push_record(shape, rec);
            }
        }
    }
}

impl<S: Pack + Footprint + Clone> Ring<S> {
    /// The `i`-th snapshot, oldest first, decoded alone.
    pub(super) fn nth_entry(&self, i: usize) -> Option<Entry<S>> {
        if i == 0 {
            return self.front.clone();
        }
        records(&self.runs, &self.blocks, self.head)
            .nth(i - 1)
            .map(|(shape, rec)| {
                unpack_entry(&mut Unpacker {
                    words: rec,
                    dims: &shape.dims,
                })
            })
    }

    /// Every snapshot with its place, decoded, oldest first.
    pub(super) fn entries(&self) -> impl Iterator<Item = Entry<S>> + '_ {
        self.front
            .iter()
            .cloned()
            .chain(
                records(&self.runs, &self.blocks, self.head).map(|(shape, rec)| {
                    unpack_entry(&mut Unpacker {
                        words: rec,
                        dims: &shape.dims,
                    })
                }),
            )
    }
}

impl<S: Pack + Footprint + Clone + PartialEq> PartialEq for Ring<S> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.entries().zip(other.entries()).all(|(a, b)| a == b)
    }
}

impl<S: Pack + Footprint + Clone + std::fmt::Debug> std::fmt::Debug for Ring<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.entries()).finish()
    }
}

impl<S: Pack + Footprint + Clone + serde::Serialize> serde::Serialize for Ring<S> {
    /// The snapshots in order, each as `(clock, stamp, snapshot, products)`:
    /// the sequence the ring wrote when it held them as structs.
    fn serialize<Z: serde::Serializer>(&self, z: Z) -> Result<Z::Ok, Z::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = z.serialize_seq(Some(self.len()))?;
        if let Some(front) = &self.front {
            seq.serialize_element(front)?;
        }
        for (shape, rec) in records(&self.runs, &self.blocks, self.head) {
            let e: Entry<S> = unpack_entry(&mut Unpacker {
                words: rec,
                dims: &shape.dims,
            });
            seq.serialize_element(&e)?;
        }
        seq.end()
    }
}

impl<'de, S: Pack + Footprint + Clone + serde::Deserialize<'de>> serde::Deserialize<'de>
    for Ring<S>
{
    /// The sequence [`Ring`]'s `Serialize` writes, each snapshot written as
    /// words as it is read.
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visit<S>(std::marker::PhantomData<S>);
        impl<'de, S: Pack + Footprint + Clone + serde::Deserialize<'de>> serde::de::Visitor<'de>
            for Visit<S>
        {
            type Value = Ring<S>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a sequence of snapshots")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut a: A,
            ) -> Result<Ring<S>, A::Error> {
                let mut ring = Ring::new();
                while let Some(e) = a.next_element::<Entry<S>>()? {
                    ring.push_back(e);
                }
                Ok(ring)
            }
        }
        d.deserialize_seq(Visit(std::marker::PhantomData))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LowerTriangle;
    use serde::{Deserialize, Serialize};

    /// A snapshot of every form a part can take: numbers, counts, an
    /// optional part there or not, nested vectors of changing lengths, and a
    /// lower triangle.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct Snap {
        w: f64,
        v: Vec<f64>,
        n: Option<Vec<u64>>,
        vv: Vec<Vec<f64>>,
        c: LowerTriangle,
        i: usize,
    }

    crate::pack_fields!(Snap { w, v, n, vv, c, i });

    impl Footprint for Snap {
        fn footprint(&self) -> usize {
            8 * (2 + self.v.len() + self.n.as_ref().map_or(0, Vec::len) + self.c.len())
                + self.vv.iter().map(|v| 8 * v.len()).sum::<usize>()
        }
    }

    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// Bits that `==` would not tell apart, or would call unequal: both
    /// zeros, NaNs with payloads, the infinities, a subnormal.
    const ODD: [u64; 6] = [
        0,
        1 << 63,
        0x7ff8_0000_0000_0001,
        0xfff4_0000_0000_00ff,
        0x7ff0_0000_0000_0000,
        1,
    ];

    fn number(s: &mut u64) -> f64 {
        let r = lcg(s);
        if r.is_multiple_of(7) {
            f64::from_bits(ODD[(r / 7) as usize % ODD.len()])
        } else {
            (r as f64 / (1u64 << 31) as f64 - 0.5) * 1e3
        }
    }

    fn snap(s: &mut u64) -> Snap {
        // A shape that holds for a run of snapshots, then changes.
        let shape = lcg(s) % 9;
        shaped(s, shape)
    }

    /// A snapshot of shape `shape`, `0..9`, its numbers drawn from `s`.
    fn shaped(s: &mut u64, shape: u64) -> Snap {
        let k = (shape % 4) as usize;
        let mut c = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..=i {
                c[i * k + j] = number(s);
                c[j * k + i] = c[i * k + j];
            }
        }
        Snap {
            w: number(s),
            v: (0..shape as usize % 3).map(|_| number(s)).collect(),
            n: shape
                .is_multiple_of(2)
                .then(|| (0..k).map(|_| lcg(s) << 31).collect()),
            vv: (0..k)
                .map(|j| (0..j + 1).map(|_| number(s)).collect())
                .collect(),
            c: LowerTriangle::from(c),
            i: lcg(s) as usize,
        }
    }

    fn stamp(s: &mut u64, i: i128) -> Stamp {
        match lcg(s) % 3 {
            0 => Stamp::Ns(-(i << 70) + i),
            1 => Stamp::Raw(number(s), number(s)),
            _ => Stamp::Int(i << 66, number(s)),
        }
    }

    /// Two snapshots alike to the bit, through their written form.
    fn entry_bits(e: &Entry<Snap>) -> Vec<u64> {
        let mut p = Packer::default();
        pack_entry(e, &mut p);
        let mut words = bits(&p.words);
        words.extend(p.dims.iter().map(|&d| d as u64));
        words
    }

    fn assert_same(ring: &Ring<Snap>, want: &VecDeque<Entry<Snap>>, at: &str) {
        assert_eq!(ring.len(), want.len(), "{at}: the length");
        let got: Vec<_> = ring.entries().collect();
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(entry_bits(g), entry_bits(w), "{at}: snapshot {i}");
        }
        let fp: usize = want.iter().map(|e| e.snap.footprint()).sum();
        assert_eq!(ring.footprint(), fp, "{at}: the counted bytes");
        assert_eq!(
            ring.places().last().map(|(_, _, bytes)| bytes),
            want.back().map(|e| e.snap.footprint()),
            "{at}"
        );
        let place = |clock: f64, stamp: Stamp| {
            let mut p = Packer::default();
            p.f64(clock);
            stamp.pack(&mut p);
            (bits(&p.words), p.dims)
        };
        assert_eq!(
            ring.back_place().map(|(c, s)| place(c, s)),
            want.back().map(|e| place(e.clock, e.stamp)),
            "{at}: the newest place"
        );
        let places: Vec<_> = ring.places().map(|(c, s, b)| (place(c, s), b)).collect();
        let wanted: Vec<_> = want
            .iter()
            .map(|e| (place(e.clock, e.stamp), e.snap.footprint()))
            .collect();
        assert_eq!(places, wanted, "{at}: places");
    }

    /// The flat ring holds what a queue of the structs holds, to the bit,
    /// under every operation and every shape a snapshot takes: pushes, pops
    /// to empty and back, thinning, a clone, and a round trip through the
    /// state's encoding, which writes the same bytes as the queue.
    #[test]
    fn the_flat_ring_holds_what_a_queue_of_structs_holds_to_the_bit() {
        let mut s = 349u64;
        let mut ring: Ring<Snap> = Ring::new();
        let mut want: VecDeque<Entry<Snap>> = VecDeque::new();
        let mut thinned = 0;
        for step in 0..4_000i128 {
            let at = format!("step {step}");
            match lcg(&mut s) % 16 {
                0..=8 => {
                    let mut decay = Products::ones((lcg(&mut s) % 3) as usize);
                    for p in &mut decay.p {
                        *p = Product(number(&mut s), lcg(&mut s) as i64 - (1 << 30));
                    }
                    let e = Entry {
                        clock: number(&mut s),
                        stamp: stamp(&mut s, step),
                        snap: snap(&mut s),
                        decay,
                    };
                    ring.push_back(e.clone());
                    want.push_back(e);
                }
                9..=11 => {
                    let popped = ring.pop_front();
                    assert_eq!(
                        popped,
                        want.pop_front().map(|e| e.snap.footprint()),
                        "{at}: the bytes popped"
                    );
                }
                // The newest taken off, as a late row's absorb does (PLAN
                // 670), and handed back whole.
                12..=13 => {
                    let popped = ring.pop_back();
                    let wanted = want.pop_back();
                    assert_eq!(
                        popped.as_ref().map(entry_bits),
                        wanted.as_ref().map(entry_bits),
                        "{at}: the snapshot popped from the back"
                    );
                }
                14 if want.len() > 1 => {
                    ring.keep_alternate();
                    let n = want.len();
                    want = std::mem::take(&mut want)
                        .into_iter()
                        .enumerate()
                        .filter(|(i, _)| (n - 1 - i).is_multiple_of(2))
                        .map(|(_, e)| e)
                        .collect();
                    thinned += 1;
                }
                _ => {
                    let bytes = rmp_serde::to_vec_named(&ring).unwrap();
                    assert_eq!(bytes, rmp_serde::to_vec_named(&want).unwrap(), "{at}");
                    ring = rmp_serde::from_slice(&bytes).unwrap();
                    let json = serde_json::to_string(&ring.clone()).unwrap();
                    assert_eq!(json, serde_json::to_string(&want).unwrap(), "{at}");
                }
            }
            assert_same(&ring, &want, &at);
            if step % 97 == 0 {
                assert_same(&ring.clone(), &want, &format!("{at}, cloned"));
            }
        }
        assert!(thinned > 50, "the stream thinned the ring {thinned} times");
    }

    /// Words as their bits, every one, NaN payloads and signed zeros
    /// among them.
    #[test]
    fn bits_are_each_word_s_bits() {
        let words = [1.5, -0.0, f64::from_bits(0x7ff8_0000_0000_0001)];
        assert_eq!(
            bits(&words),
            [1.5f64.to_bits(), 1 << 63, 0x7ff8_0000_0000_0001]
        );
        assert!(bits(&[]).is_empty());
    }

    /// A snapshot whose counted bytes its shape does not fix: a number it
    /// holds, so two of one shape may be counted apart.
    #[derive(Debug, Clone, PartialEq)]
    struct Counted {
        v: Vec<f64>,
        bytes: usize,
    }

    crate::pack_fields!(Counted { v, bytes });

    impl Footprint for Counted {
        fn footprint(&self) -> usize {
            self.bytes
        }
    }

    /// Snapshots of one shape whose counted bytes change are counted each
    /// at its own: a run is one shape and one count of bytes, so a snapshot
    /// written in the run's shape but counted apart starts a run of its own,
    /// and the ring's bytes, the newest's and each one popped are the
    /// queue's.
    #[test]
    fn snapshots_of_one_shape_counted_apart_are_each_counted_at_their_own() {
        let mut ring: Ring<Counted> = Ring::new();
        let mut want: VecDeque<Counted> = VecDeque::new();
        let mut s = 5u64;
        let mut runs = 0;
        for step in 0..600i128 {
            if lcg(&mut s).is_multiple_of(3) {
                let popped = ring.pop_front();
                assert_eq!(popped, want.pop_front().map(|c| c.bytes), "step {step}");
            } else {
                let snap = Counted {
                    v: vec![number(&mut s); 3],
                    bytes: 100 + 8 * (step as usize / 7 % 3),
                };
                if want.back().is_some_and(|b| b.bytes != snap.bytes) {
                    runs += 1;
                }
                ring.push_back(Entry {
                    clock: step as f64,
                    stamp: Stamp::Ns(step),
                    snap: snap.clone(),
                    decay: Products::ones(0),
                });
                want.push_back(snap);
            }
            let total: usize = want.iter().map(|c| c.bytes).sum();
            assert_eq!(ring.footprint(), total, "step {step}");
            assert_eq!(
                ring.places().last().map(|(_, _, bytes)| bytes),
                want.back().map(|c| c.bytes),
                "step {step}"
            );
            let places: Vec<usize> = ring.places().map(|(_, _, b)| b).collect();
            let wanted: Vec<usize> = want.iter().map(|c| c.bytes).collect();
            assert_eq!(places, wanted, "step {step}");
        }
        assert!(runs > 50, "the bytes changed within a shape {runs} times");
    }

    /// A target's moments written as a snapshot holds them read back as they
    /// were decayed, fresh, over other moments and refilled: at decay 1 with
    /// the low parts of their sums of squares, under one below 1 without.
    #[test]
    fn target_moments_pack_and_read_back() {
        use crate::ewcov::TargetMoments;
        let filled = |w: f64| {
            let mut t = TargetMoments::new(2);
            t.keep_square_lo();
            for (i, y) in [1.0, 2.5, -4.0].into_iter().enumerate() {
                for j in 0..2 {
                    t.learn(j, y + j as f64, 0.5, 0.5, 1.0, w * (1.0 + i as f64 / 7.0));
                }
            }
            t
        };
        for (t, lam) in [1e-200, 3.0]
            .into_iter()
            .flat_map(|w| [(filled(w), 1.0), (filled(w), 0.5)])
        {
            let want = t.decayed(lam);
            let mut p = Packer::default();
            t.write_decayed(lam, &mut p);
            fn from<'a>(p: &'a Packer) -> Unpacker<'a> {
                Unpacker {
                    words: &p.words,
                    dims: &p.dims,
                }
            }
            assert_eq!(TargetMoments::unpack(&mut from(&p)), want, "{lam}");
            let mut over = filled(3.0);
            over.unpack_into(&mut from(&p));
            assert_eq!(over, want, "{lam}");
            let mut shaped = want.clone();
            shaped.learn(0, 99.0, 0.5, 0.5, 1.0, 1.0);
            assert_ne!(shaped, want, "{lam}");
            shaped.refill(&mut from(&p));
            assert_eq!(shaped, want, "{lam}");
            let mut q = Packer::default();
            want.pack(&mut q);
            assert_eq!(q.words, p.words, "{lam}");

            assert_eq!(q.dims, p.dims, "{lam}");
        }
    }

    /// A snapshot decoded into the boundary's place, over a snapshot of
    /// another shape, reads what one decoded fresh reads, to the bit, its
    /// lower triangle among it.
    #[test]
    fn a_snapshot_decoded_into_the_boundary_reads_the_same_as_one_decoded_fresh() {
        let mut s = 7u64;
        for _ in 0..500 {
            let (a, b) = (snap(&mut s), snap(&mut s));
            let mut p = Packer::default();
            b.pack(&mut p);
            let mut into = a.clone();
            into.unpack_into(&mut Unpacker {
                words: &p.words,
                dims: &p.dims,
            });
            let fresh = Snap::unpack(&mut Unpacker {
                words: &p.words,
                dims: &p.dims,
            });
            let all = |x: &Snap| {
                let mut p = Packer::default();
                x.pack(&mut p);
                (bits(&p.words), p.dims)
            };
            assert_eq!(all(&into), all(&b));
            assert_eq!(all(&fresh), all(&b));
            let k = b.c.len().isqrt();
            let lower = |c: &LowerTriangle| -> Vec<u64> {
                (0..k)
                    .flat_map(|i| (0..=i).map(move |j| (i, j)))
                    .map(|(i, j)| c.get(k, i, j).to_bits())
                    .collect()
            };
            assert_eq!(lower(&into.c), lower(&b.c), "the lower triangle");
            assert_eq!(lower(&fresh.c), lower(&b.c), "the lower triangle");
        }
    }

    /// A snapshot refilled over one of its own shape -- its numbers alone,
    /// no dimension read -- reads what one decoded fresh reads, to the bit;
    /// and a snapshot written against a shape writes out no dimension
    /// where it is that shape, and every one where it is not.
    #[test]
    fn a_snapshot_refilled_over_one_of_its_shape_reads_as_one_decoded_fresh() {
        let mut s = 371u64;
        let all = |x: &Snap| {
            let mut p = Packer::default();
            x.pack(&mut p);
            (bits(&p.words), p.dims)
        };
        for _ in 0..500 {
            let (a, b) = (lcg(&mut s) % 9, lcg(&mut s) % 9);
            let (x, y) = (shaped(&mut s, a), shaped(&mut s, a));
            let (_, dims) = all(&y);
            let mut p = Packer::default();
            y.pack(&mut p);
            let mut into = x.clone();
            into.refill(&mut Unpacker {
                words: &p.words,
                dims: &[],
            });
            assert_eq!(all(&into), all(&y), "shape {a}");
            // And with its place: every stamp's form, and 0 to 2 products.
            let form = lcg(&mut s);
            let entry = |s: &mut u64, snap: Snap| {
                let mut decay = Products::ones((form % 3) as usize);
                for p in &mut decay.p {
                    *p = Product(number(s), lcg(s) as i64 - (1 << 40));
                }
                let stamp = match (form / 3) % 3 {
                    0 => Stamp::Ns(-(i128::from(lcg(s)) << 70) + 5),
                    1 => Stamp::Raw(number(s), number(s)),
                    _ => Stamp::Int(i128::from(lcg(s)) << 66, number(s)),
                };
                Entry {
                    clock: number(s),
                    stamp,
                    snap,
                    decay,
                }
            };
            let (mut e, f) = (entry(&mut s, x.clone()), entry(&mut s, y.clone()));
            let mut p = Packer::default();
            pack_entry(&f, &mut p);
            refill_entry(
                &mut e,
                &mut Unpacker {
                    words: &p.words,
                    dims: &[],
                },
            );
            assert_eq!(entry_bits(&e), entry_bits(&f), "shape {a}, form {form}");
            // Written against its own shape, and against another's.
            let z = shaped(&mut s, b);
            let (_, other) = all(&z);
            for (expect, same) in [(&dims, true), (&other, a == b)] {
                let mut p = Packer {
                    expect,
                    same: true,
                    ..Packer::default()
                };
                y.pack(&mut p);
                let (words, written) = p.written();
                assert_eq!(bits(&words), all(&y).0, "shapes {a} and {b}");
                match written {
                    None => assert!(same && *expect == dims, "shapes {a} and {b}"),
                    Some(d) => assert_eq!((d, same), (dims.clone(), false), "shapes {a} and {b}"),
                }
            }
        }
    }

    /// A lower triangle decoded over one of any other side reads the one
    /// written, at its own side: a side whose square is twice the new side
    /// (4 for 8) among them.
    #[test]
    fn a_lower_triangle_decoded_over_another_side_reads_its_own() {
        let mut s = 236u64;
        let tri = |k: usize, s: &mut u64| {
            let mut c = vec![0.0; k * k];
            for i in 0..k {
                for j in 0..=i {
                    c[i * k + j] = number(s);
                    c[j * k + i] = c[i * k + j];
                }
            }
            LowerTriangle::from(c)
        };
        for a in 0..10 {
            for b in 0..10 {
                let (mut into, want) = (tri(a, &mut s), tri(b, &mut s));
                let mut p = Packer::default();
                want.pack(&mut p);
                into.unpack_into(&mut Unpacker {
                    words: &p.words,
                    dims: &p.dims,
                });
                assert_eq!(into.len(), b * b, "side {a} read as {b}");
                for i in 0..b {
                    for j in 0..=i {
                        assert_eq!(
                            into.get(b, i, j).to_bits(),
                            want.get(b, i, j).to_bits(),
                            "side {a} read as {b}: ({i}, {j})"
                        );
                    }
                }
            }
        }
    }

    /// A snapshot of one shape: `m` numbers, and an optional part of `m`
    /// counts.
    fn fixed(s: &mut u64, m: usize, step: i128) -> Entry<Snap> {
        Entry {
            clock: number(s),
            stamp: Stamp::Ns(step),
            snap: Snap {
                w: number(s),
                v: (0..m).map(|_| number(s)).collect(),
                n: Some((0..m).map(|_| lcg(s)).collect()),
                vv: vec![],
                c: LowerTriangle::from(vec![]),
                i: 3,
            },
            decay: Products::ones(0),
        }
    }

    /// Each block's capacity, oldest first.
    fn capacities(ring: &Ring<Snap>) -> Vec<usize> {
        ring.blocks.iter().map(Vec::capacity).collect()
    }

    /// What the layout keeps true whatever happens to the ring: the words
    /// it says the later snapshots hold are theirs, which sizes each new
    /// block; neighbouring runs differ in shape (a snapshot of the newest
    /// run's shape joins it), and an empty ring of later snapshots keeps one
    /// block at most, empty.
    fn assert_layout(ring: &Ring<Snap>, at: &str) {
        let held: usize = ring.runs.iter().map(|r| r.shape.words * r.count).sum();
        assert_eq!(ring.words, held, "{at}: the words held");
        let counted: usize = ring.runs.iter().map(|r| r.count).sum();
        assert_eq!(ring.later, counted, "{at}: the later snapshots");
        for pair in ring.runs.iter().collect::<Vec<_>>().windows(2) {
            assert_ne!(pair[0].shape, pair[1].shape, "{at}: two runs of a shape");
        }
        if ring.later == 0 {
            assert!(ring.blocks.len() <= 1, "{at}: {} blocks", ring.blocks.len());
            assert!(ring.blocks.iter().all(Vec::is_empty), "{at}: a block left");
        }
        let used: usize = ring.blocks.iter().map(Vec::len).sum();
        assert_eq!(used - ring.head, ring.words, "{at}: the words written");
    }

    /// A ring's blocks are never grown: a push leaves every block there as
    /// it was made and adds one at the end where the newest lacks the room;
    /// a pop takes blocks from the front alone; and the layout holds under
    /// every operation of the reference stream.
    #[test]
    fn a_ring_never_grows_a_block_and_keeps_its_layout() {
        let mut s = 353u64;
        let mut ring: Ring<Snap> = Ring::new();
        let mut want: VecDeque<Entry<Snap>> = VecDeque::new();
        let (mut grew, mut emptied) = (0, 0);
        for step in 0..4_000i128 {
            let at = format!("step {step}");
            let before = capacities(&ring);
            match lcg(&mut s) % 16 {
                0..=8 => {
                    let e = Entry {
                        clock: number(&mut s),
                        stamp: stamp(&mut s, step),
                        snap: snap(&mut s),
                        decay: Products::ones(0),
                    };
                    ring.push_back(e.clone());
                    want.push_back(e);
                    let after = capacities(&ring);
                    assert_eq!(after[..before.len()], before, "{at}: a block grown");
                    grew += usize::from(after.len() > before.len());
                }
                9..=14 => {
                    let had = ring.later;
                    ring.pop_front();
                    want.pop_front();
                    let after = capacities(&ring);
                    assert_eq!(after, before[before.len() - after.len()..], "{at}");
                    emptied += usize::from(had > 0 && ring.later == 0 && before.len() > 1);
                }
                _ if !want.is_empty() => {
                    ring.keep_alternate();
                    let n = want.len();
                    want = std::mem::take(&mut want)
                        .into_iter()
                        .enumerate()
                        .filter(|(i, _)| (n - 1 - i).is_multiple_of(2))
                        .map(|(_, e)| e)
                        .collect();
                }
                _ => {}
            }
            assert_layout(&ring, &at);
            assert_same(&ring, &want, &at);
        }
        assert!(grew > 20, "a push made a new block {grew} times");
        assert!(
            emptied > 5,
            "a ring of several blocks emptied {emptied} times"
        );
    }

    /// A ring of one shape keeps four of its snapshots to a block while it
    /// is small, and later a sixteenth of what it holds: about 16 ln N
    /// blocks for N snapshots, with spare room of about a sixteenth. Popped
    /// to its boundary, it keeps one block, empty, and reads what is pushed
    /// next.
    #[test]
    fn a_ring_s_blocks_hold_four_snapshots_then_a_sixteenth_of_the_ring() {
        let mut s = 548u64;
        let mut ring: Ring<Snap> = Ring::new();
        let mut want: VecDeque<Entry<Snap>> = VecDeque::new();
        for step in 0..5 {
            let e = fixed(&mut s, 40, step);
            ring.push_back(e.clone());
            want.push_back(e);
        }
        let n = ring.runs[0].shape.words;
        assert!(n > MIN_BLOCK, "a snapshot of {n} words");
        assert_eq!(
            ring.blocks.iter().filter(|b| !b.is_empty()).count(),
            1,
            "four snapshots of {n} words in one block: {:?}",
            capacities(&ring)
        );
        for step in 5..10_001 {
            let e = fixed(&mut s, 40, step);
            ring.push_back(e.clone());
            want.push_back(e);
        }
        assert_layout(&ring, "pushed");
        assert_same(&ring, &want, "pushed");
        let blocks = ring.blocks.len();
        let bound = 16.0 * (ring.words as f64 / (4 * n) as f64).ln() + 20.0;
        assert!(
            (blocks as f64) < bound,
            "{blocks} blocks for {} snapshots",
            ring.later
        );
        let spare: usize = ring.blocks.iter().map(|b| b.capacity() - b.len()).sum();
        assert!(
            spare <= ring.words / 16 + 4 * n + blocks * n,
            "{spare} words spare of {}",
            ring.words
        );
        while ring.later > 0 {
            ring.pop_front();
            want.pop_front();
        }
        assert_layout(&ring, "popped");
        assert_eq!(ring.blocks.len(), 1, "one block kept");
        for step in 0..3 {
            let e = fixed(&mut s, 40, step);
            ring.push_back(e.clone());
            want.push_back(e);
        }
        assert_layout(&ring, "pushed again");
        assert_same(&ring, &want, "pushed again");
    }

    /// Decoding the next snapshot into the boundary's place reuses its
    /// vectors, the one inside an optional part among them, where they have
    /// the room.
    #[test]
    fn the_boundary_is_decoded_into_its_own_vectors() {
        let mut s = 339u64;
        let mut ring: Ring<Snap> = Ring::new();
        for step in 0..3 {
            ring.push_back(fixed(&mut s, 6, step));
        }
        let ptrs = |ring: &Ring<Snap>| {
            let snap = &ring.front().unwrap().snap;
            (snap.v.as_ptr(), snap.n.as_ref().unwrap().as_ptr())
        };
        let before = ptrs(&ring);
        ring.pop_front();
        assert_eq!(ptrs(&ring), before, "the boundary's vectors reused");
    }

    /// Two rings are equal where they hold equal snapshots, as many: a
    /// ring and a longer one that starts with it are not. Its debug form
    /// lists its snapshots, and its encoding refuses what is no sequence by
    /// saying what it expected.
    #[test]
    fn a_ring_compares_prints_and_refuses_by_its_snapshots() {
        let mut s = 808u64;
        // Numbers `==` holds equal to themselves: no NaN.
        let fixed = |s: &mut u64, step| {
            let mut e = fixed(s, 3, step);
            e.clock = step as f64;
            e.snap.w = 0.5;
            e.snap.v = vec![1.0, -2.0, step as f64];
            e
        };
        let mut ring: Ring<Snap> = Ring::new();
        let mut want: Vec<Entry<Snap>> = vec![];
        for step in 0..6 {
            let e = fixed(&mut s, step);
            ring.push_back(e.clone());
            want.push(e);
        }
        assert!(ring == ring.clone());
        let mut longer = ring.clone();
        longer.push_back(fixed(&mut s, 6));
        assert!(ring != longer && longer != ring, "a longer ring");
        let mut other: Ring<Snap> = Ring::new();
        for (i, e) in want.iter().enumerate() {
            let mut e = e.clone();
            if i == 4 {
                e.snap.w += 1.0;
            }
            other.push_back(e);
        }
        assert!(ring != other, "a snapshot differs");
        assert_eq!(format!("{ring:?}"), format!("{want:?}"));
        let err = serde_json::from_str::<Ring<Snap>>("3").unwrap_err();
        assert!(err.to_string().contains("a sequence of snapshots"), "{err}");
    }

    /// A snapshot written straight from the accumulator is the one written
    /// from the struct made of it, to the bit and dimension for dimension,
    /// decayed and not, with the low part and without.
    #[test]
    fn a_view_of_an_accumulator_is_written_as_its_snapshot_is() {
        use crate::window::{Moments, MomentsOf};
        let mut cov = crate::EwCov::new(2);
        for i in 0..5 {
            let v = f64::from(i);
            cov.update(&[v, v * v], 1.0, 0.5 + v);
        }
        let mut kept = cov.clone();
        kept.keep_square_lo();
        kept.update(&[1.0, 2.0], 1.0, 1e-3);
        for cov in [cov, kept] {
            for lam in [1.0, 0.5] {
                let (mut a, mut b) = (Packer::default(), Packer::default());
                MomentsOf { cov: &cov, lam }.write(&mut a);
                Moments::of(&cov, lam).pack(&mut b);
                let case = format!("lam {lam}, low part {}", cov.q_lo().is_some());
                assert_eq!(bits(&a.words), bits(&b.words), "{case}");
                assert_eq!(a.dims, b.dims, "{case}");
            }
        }
    }

    /// A diagonal snapshot counts the bytes it holds: three words, its two
    /// vectors, and the low part where kept.
    #[test]
    fn a_diagonal_snapshot_counts_its_bytes() {
        use crate::window::DiagMoments;
        let mut plain = crate::EwCovDiag::with_precision_prior(2, 0.5).unwrap();
        plain.update(&[1.0, 2.0], 1.0, 0.5);
        let mut kept = plain.clone();
        kept.keep_square_lo();
        kept.update(&[1.0, 2.0], 1.0, 1e-3);
        for cov in [plain, kept] {
            for lam in [1.0, 0.5] {
                let low = lam == 1.0 && cov.q_lo().is_some();
                // w, rows and q; two means and two second moments.
                let bytes = 8 * (3 + 2 + 2 + usize::from(low));
                assert_eq!(DiagMoments::of(&cov, lam).footprint(), bytes, "{lam} {low}");
            }
        }
    }

    /// Popped from the newest back across several blocks, the ring keeps its
    /// layout and reads each remaining snapshot, by its place too; at its
    /// boundary it keeps one block, empty, and takes what is pushed next.
    #[test]
    fn a_ring_popped_from_the_back_over_its_blocks_keeps_its_layout() {
        let mut s = 367u64;
        let mut ring: Ring<Snap> = Ring::new();
        let mut want: VecDeque<Entry<Snap>> = VecDeque::new();
        for step in 0..30 {
            let e = fixed(&mut s, 40, step);
            ring.push_back(e.clone());
            want.push_back(e);
        }
        assert!(ring.blocks.len() > 2, "{:?}", capacities(&ring));
        while !want.is_empty() {
            let at = format!("at {} snapshots", want.len());
            for i in 0..=want.len() {
                assert_eq!(
                    ring.nth_entry(i).as_ref().map(entry_bits),
                    want.get(i).map(entry_bits),
                    "{at}: snapshot {i}"
                );
            }
            if want.len() == 1 {
                assert_eq!(ring.blocks.len(), 1, "one block kept");
            }
            let popped = ring.pop_back();
            assert_eq!(
                popped.as_ref().map(entry_bits),
                want.pop_back().as_ref().map(entry_bits),
                "{at}"
            );
            assert_layout(&ring, &at);
            assert_same(&ring, &want, &at);
        }
        assert!(ring.pop_back().is_none());
        for step in 0..30 {
            let e = fixed(&mut s, 40, step);
            ring.push_back(e.clone());
            want.push_back(e);
            assert_layout(&ring, "pushed again");
        }
        assert_same(&ring, &want, "pushed again");
    }
}

/// A window's older part, a stack: each entry the pooled sums of its own
/// block of rows and of every later one that was there when the stack was
/// built ([`super::Stacks`]). Built newest first, so its top is the oldest,
/// which is the entry a read pools and the first to leave. The top is held
/// as the struct a model reads, the rest as words, as [`Ring`] holds its
/// own.
///
/// An entry comes to the top on every row of a full window, and most rows
/// read its weights alone: where the model can say which those are
/// ([`Pack::COUNTS`]), they are all that is decoded, and the entry's words
/// stay where they were for a reader of the rest ([`Self::top_into`]). The
/// entry after one that was read whole is decoded whole, as a model that
/// solves on every row reads them all.
pub(super) struct Stack<S> {
    top: Option<Entry<S>>,
    /// The words of the top still held at the end of the last block, where
    /// its counts alone are decoded: 0 where the whole of it is.
    held: usize,
    /// Whether the top has been read whole ([`Self::top`]'s reader alone
    /// knows, so [`Self::read_whole`] tells). Not state, and moves no bit.
    whole: AtomicBool,
    /// The entries below the top: their shapes and words, newest first.
    runs: Vec<Run>,
    blocks: Vec<Block>,
    /// The blocks the entries that have left emptied, last filled last, for
    /// the next stack built to fill: a wide window's are megabytes, which
    /// cost more to ask the system for again than to write.
    spare: Vec<Block>,
    below: usize,
    words: usize,
    /// The newest entry's place, the stack's bottom.
    newest: Option<(f64, Stamp)>,
    /// Whether the top has the shape of the newest run below it
    /// ([`Pack::refill`]).
    shaped: bool,
}

/// Room for entries, `used` of its words written: the rest holds what an
/// earlier entry left, to be written over.
#[derive(Debug)]
struct Block {
    pub(crate) words: Vec<f64>,
    used: usize,
}

impl Block {
    fn fits(&self, n: usize) -> bool {
        self.words.len() - self.used >= n
    }
}

impl Clone for Block {
    fn clone(&self) -> Self {
        Self {
            words: self.words[..self.used].to_vec(),
            used: self.used,
        }
    }
}

impl<S: Clone> Clone for Stack<S> {
    fn clone(&self) -> Self {
        Self {
            top: self.top.clone(),
            held: self.held,
            whole: AtomicBool::new(self.whole.load(Relaxed)),
            runs: self.runs.clone(),
            blocks: self.blocks.clone(),
            spare: Vec::new(),
            below: self.below,
            words: self.words,
            newest: self.newest,
            shaped: self.shaped,
        }
    }
}

impl<S> Stack<S> {
    pub(super) fn new() -> Self {
        Self {
            top: None,
            held: 0,
            whole: AtomicBool::new(false),
            runs: Vec::new(),
            blocks: Vec::new(),
            spare: Vec::new(),
            below: 0,
            words: 0,
            newest: None,
            shaped: false,
        }
    }

    pub(super) fn len(&self) -> usize {
        usize::from(self.top.is_some()) + self.below
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The oldest entry, of which a caller reads its place and its counts
    /// ([`Pack::refill_counts`]): [`Self::top_into`] gives the whole.
    pub(super) fn top(&self) -> Option<&Entry<S>> {
        self.top.as_ref()
    }

    /// The top's words and dimensions, where its counts alone are decoded.
    fn top_words(&self) -> Option<Unpacker<'_>> {
        let (run, block) = (self.runs.last()?, self.blocks.last()?);
        (self.held > 0).then(|| Unpacker {
            words: &block.words[block.used - self.held..block.used],
            dims: &run.shape.dims,
        })
    }

    /// The newest entry's clock and stamp.
    pub(super) fn newest(&self) -> Option<(f64, Stamp)> {
        self.newest
    }

    /// The entries below the top, oldest first.
    fn records(&self) -> impl Iterator<Item = (&Shape, &[f64])> + '_ {
        // The top's own words, where they are still held, are the last
        // block's last.
        let mut b = self.blocks.len();
        let mut left = match self.blocks.last() {
            Some(last) if self.held > 0 => {
                b -= 1;
                last.used - self.held
            }
            _ => 0,
        };
        self.runs
            .iter()
            .rev()
            .flat_map(|run| std::iter::repeat_n(&run.shape, run.count))
            .map(move |shape| {
                while left == 0 {
                    b -= 1;
                    left = self.blocks[b].used;
                }
                let rec = &self.blocks[b].words[left - shape.words..left];
                left -= shape.words;
                (shape, rec)
            })
    }

    /// A last block with room for `n` more words.
    fn room(&mut self, n: usize) {
        if self.blocks.last().is_some_and(|b| b.fits(n)) {
            return;
        }
        let block = match self.spare.pop() {
            Some(b) if b.fits(n) => b,
            _ => Block {
                words: vec![0.0; (4 * n).max(self.words / 16).max(MIN_BLOCK)],
                used: 0,
            },
        };
        self.blocks.push(block);
    }

    /// Count an entry of `n` words just written at the end of the last
    /// block, in the last run's shape where `dims` is `None`.
    fn record(&mut self, dims: Option<Vec<usize>>, footprint: usize, n: usize, at: (f64, Stamp)) {
        match (self.runs.last_mut(), dims) {
            (Some(run), None) if run.shape.footprint == footprint => run.count += 1,
            (last, dims) => {
                let dims = dims
                    .map(Vec::into_boxed_slice)
                    .or_else(|| last.map(|r| r.shape.dims.clone()))
                    .unwrap_or_default();
                self.runs.push(Run {
                    shape: Shape {
                        dims,
                        words: n,
                        footprint,
                    },
                    count: 1,
                });
            }
        }
        self.count_one(n, at);
    }

    fn count_one(&mut self, n: usize, at: (f64, Stamp)) {
        if let Some(b) = self.blocks.last_mut() {
            b.used += n;
        }
        self.below += 1;
        self.words += n;
        if self.newest.is_none() {
            self.newest = Some(at);
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The entries this thread has formed from words ([`Stack::build`]).
    pub(super) static IN_PLACE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The words of an entry's place under `dims`: its clock, its stamp and its
/// running products.
fn place_words(dims: &[usize]) -> Option<usize> {
    let (&form, &products) = (dims.first()?, dims.get(1)?);
    Some(1 + if form > 1 { 3 } else { 2 } + 2 * products)
}

impl<S: Pack + Footprint + Clone> Stack<S> {
    /// Hold an entry older than every one held, as words: [`Self::raise`]
    /// follows the last of a run of them.
    pub(super) fn put(&mut self, clock: f64, stamp: Stamp, decay: Products, snap: &S) {
        debug_assert!(self.top.is_none(), "a raised stack takes a push");
        debug_assert!(self.held == 0, "the top's words are at the end");
        let mut p = Packer::default();
        if let Some(run) = self.runs.last() {
            p.words.reserve(run.shape.words);
            p.expect = &run.shape.dims;
            p.same = true;
        }
        p.f64(clock);
        stamp.pack(&mut p);
        decay.pack(&mut p);
        snap.pack(&mut p);
        let (rec, dims) = p.written();
        self.room(rec.len());
        if let Some(b) = self.blocks.last_mut() {
            b.words[b.used..b.used + rec.len()].copy_from_slice(&rec);
        }
        self.record(dims, snap.footprint(), rec.len(), (clock, stamp));
    }

    /// Let go of the top's words.
    fn release(&mut self) {
        let held = std::mem::take(&mut self.held);
        if held == 0 {
            return;
        }
        if let Some(block) = self.blocks.last_mut() {
            block.used -= held;
        }
        // Kept for the top's dimensions.
        if self.runs.last().is_some_and(|r| r.count == 0) {
            self.runs.pop();
        }
    }

    /// Decode the whole of the top, where its counts alone are.
    pub(super) fn fill_top(&mut self) {
        if self.held == 0 {
            return;
        }
        if let (Some(top), Some(run), Some(block)) =
            (self.top.as_mut(), self.runs.last(), self.blocks.last())
        {
            let mut from = Unpacker {
                words: &block.words[block.used - self.held..block.used],
                dims: &run.shape.dims,
            };
            refill_entry(top, &mut from);
        }
        self.release();
    }

    /// Note that the top is read whole.
    #[inline]
    pub(super) fn read_whole(&self) {
        self.whole.store(true, Relaxed);
    }

    /// Whether the whole of the top is decoded.
    pub(super) fn top_is_whole(&self) -> bool {
        self.held == 0
    }

    /// Write the top's sums over `into`, where its counts alone are decoded.
    pub(super) fn top_into(&self, into: &mut Option<S>) {
        let Some(mut from) = self.top_words() else {
            return;
        };
        from.f64();
        Stamp::unpack(&mut from);
        Products::unpack(&mut from);
        match into {
            Some(s) => s.unpack_into(&mut from),
            None => *into = Some(S::unpack(&mut from)),
        }
    }

    /// The top with its place, whole.
    fn whole_top(&self) -> Option<Entry<S>> {
        match self.top_words() {
            Some(mut from) => Some(unpack_entry(&mut from)),
            None => self.top.clone(),
        }
    }

    /// Decode the oldest entry held as words into the top: of one in the
    /// shape of the entry that leaves, its counts alone.
    pub(super) fn raise(&mut self) {
        self.release();
        while self.blocks.last().is_some_and(|b| b.used == 0) {
            self.spare.extend(self.blocks.pop());
        }
        let (Some(run), Some(block)) = (self.runs.last_mut(), self.blocks.last_mut()) else {
            self.top = None;
            self.newest = None;
            self.shaped = false;
            return;
        };
        let start = block.used - run.shape.words;
        let mut from = Unpacker {
            words: &block.words[start..block.used],
            dims: &run.shape.dims,
        };
        let whole = std::mem::take(self.whole.get_mut());
        match self.top.as_mut() {
            Some(top) if self.shaped && S::COUNTS && !whole => {
                top.clock = from.f64();
                top.stamp.refill(&mut from);
                top.decay.refill(&mut from);
                top.snap.refill_counts(&mut from);
                self.held = run.shape.words;
            }
            Some(top) if self.shaped => refill_entry(top, &mut from),
            Some(top) => unpack_entry_into(top, &mut from),
            None => self.top = Some(unpack_entry(&mut from)),
        }
        self.words -= run.shape.words;
        self.below -= 1;
        run.count -= 1;
        self.shaped = run.count > 0;
        if self.held == 0 {
            block.used = start;
            if run.count == 0 {
                self.runs.pop();
            }
        }
    }

    /// Hold an entry older than every one held.
    pub(super) fn push(&mut self, e: Entry<S>) {
        self.fill_top();
        if let Some(top) = self.top.take() {
            self.put(top.clock, top.stamp, top.decay, &top.snap);
        } else {
            self.newest = Some((e.clock, e.stamp));
        }
        self.top = Some(e);
        self.shaped = false;
    }

    /// Drop the oldest entry: the bytes the budget counted of it.
    pub(super) fn drop_top(&mut self) -> Option<usize> {
        let footprint = self.top.as_ref()?.snap.footprint();
        self.raise();
        Some(footprint)
    }

    /// Take the oldest entry out.
    pub(super) fn pop(&mut self) -> Option<Entry<S>> {
        self.fill_top();
        let e = self.top.take()?;
        self.shaped = false;
        self.raise();
        Some(e)
    }

    /// The bytes the budget counts of every entry.
    pub(super) fn footprint(&self) -> usize {
        self.top.as_ref().map_or(0, |e| e.snap.footprint())
            + self
                .runs
                .iter()
                .map(|r| r.shape.footprint * r.count)
                .sum::<usize>()
    }

    /// Each entry's clock, stamp and counted bytes, oldest first.
    pub(super) fn places(&self) -> impl Iterator<Item = (f64, Stamp, usize)> + '_ {
        let top = self
            .top
            .as_ref()
            .map(|e| (e.clock, e.stamp, e.snap.footprint()));
        top.into_iter().chain(self.records().map(|(shape, rec)| {
            let mut from = Unpacker {
                words: rec,
                dims: &shape.dims,
            };
            let clock = from.f64();
            (clock, Stamp::unpack(&mut from), shape.footprint)
        }))
    }

    /// The `i`-th entry, oldest first, decoded alone.
    pub(super) fn nth_entry(&self, i: usize) -> Option<Entry<S>> {
        if i == 0 {
            return self.whole_top();
        }
        self.records().nth(i - 1).map(|(shape, rec)| {
            unpack_entry(&mut Unpacker {
                words: rec,
                dims: &shape.dims,
            })
        })
    }

    /// Every entry with its place, decoded, oldest first.
    pub(super) fn entries(&self) -> impl Iterator<Item = Entry<S>> + '_ {
        self.whole_top()
            .into_iter()
            .chain(self.records().map(|(shape, rec)| {
                unpack_entry(&mut Unpacker {
                    words: rec,
                    dims: &shape.dims,
                })
            }))
    }
}

impl<S: Aggregate> Stack<S> {
    /// Build the stack, empty now, of every block of `back`, which is left
    /// empty: newest first, each entry the one before it with one block more,
    /// its weights of the products `now`. An entry is formed in its place
    /// from the words of the one before and of the block
    /// ([`Aggregate::pool_words`]), and through the structs where a model
    /// cannot take the two so.
    pub(super) fn build(&mut self, back: &mut Ring<S>, now: Products) {
        debug_assert!(self.is_empty(), "a stack is built of nothing");
        let mut sums: Option<S> = None;
        let mut block: Option<Entry<S>> = None;
        let (mut b, mut left) = (back.blocks.len(), 0);
        for run in back.runs.iter().rev() {
            let shape = &run.shape;
            for _ in 0..run.count {
                while left == 0 {
                    b -= 1;
                    left = back.blocks[b].len();
                }
                let rec = &back.blocks[b][left - shape.words..left];
                left -= shape.words;
                if self.pool_next(rec, &shape.dims, now) {
                    sums = None;
                    continue;
                }
                let mut from = Unpacker {
                    words: rec,
                    dims: &shape.dims,
                };
                match block.as_mut() {
                    Some(e) => unpack_entry_into(e, &mut from),
                    None => block = Some(unpack_entry(&mut from)),
                }
                if let Some(e) = &block {
                    self.pool_entry(e, now, &mut sums);
                }
            }
        }
        if let Some(e) = &back.front {
            self.pool_entry(e, now, &mut sums);
        }
        back.clear();
        self.raise();
        // What this stack had no use for: the room kept is never more than
        // the last one filled.
        self.spare = Vec::new();
    }

    /// The entry after the last one built, `e` its block, through the
    /// structs: `sums` holds the last one's where it is there.
    fn pool_entry(&mut self, e: &Entry<S>, now: Products, sums: &mut Option<S>) {
        if sums.is_none() {
            *sums = self.records().next().map(|(shape, rec)| {
                unpack_entry(&mut Unpacker {
                    words: rec,
                    dims: &shape.dims,
                })
                .snap
            });
        }
        let acc = sums.get_or_insert_with(|| e.snap.emptied());
        let (f, n) = now.factors(e.decay);
        acc.pool_in(&e.snap, &f[..n], true);
        self.put(e.clock, e.stamp, now, acc);
    }

    /// [`Self::pool_entry`] of the block whose words are `rec`, in place;
    /// `false` where the two are to be decoded.
    fn pool_next(&mut self, rec: &[f64], dims: &[usize], now: Products) -> bool {
        let Some(shape) = self.runs.last().map(|r| &r.shape) else {
            return false;
        };
        let Some(h) = place_words(dims).filter(|_| shape.dims.get(..2) == dims.get(..2)) else {
            return false;
        };
        let n = shape.words;
        self.room(n);
        let Some(shape) = self.runs.last().map(|r| &r.shape) else {
            return false;
        };
        let (last, earlier) = match self.blocks.split_last_mut() {
            Some(x) => x,
            None => return false,
        };
        let (held, free) = last.words.split_at_mut(last.used);
        let newer = match held.len() {
            0 => match earlier.last() {
                Some(b) => &b.words[b.used - n..b.used],
                None => return false,
            },
            used => &held[used - n..],
        };
        let out = &mut free[..n];
        let mut from = Unpacker { words: rec, dims };
        let clock = from.f64();
        let stamp = Stamp::unpack(&mut from);
        let then = Products::unpack(&mut from);
        let (f, m) = now.factors(then);
        if !S::pool_words(
            &mut out[h..],
            (&newer[h..], &shape.dims[2..]),
            (&rec[h..], &dims[2..]),
            &f[..m],
        ) {
            return false;
        }
        let place = h - 2 * m;
        out[..place].copy_from_slice(&rec[..place]);
        out[place..h].copy_from_slice(&newer[place..h]);
        if let Some(run) = self.runs.last_mut() {
            run.count += 1;
        }
        self.count_one(n, (clock, stamp));
        #[cfg(test)]
        IN_PLACE.with(|c| c.set(c.get() + 1));
        true
    }
}

impl<S> Ring<S> {
    /// Hold nothing, keeping one block for what is pushed next.
    fn clear(&mut self) {
        self.front = None;
        self.runs.clear();
        self.later = 0;
        self.blocks.truncate(1);
        if let Some(b) = self.blocks.front_mut() {
            b.clear();
        }
        self.head = 0;
        self.words = 0;
        self.newest = None;
        self.shaped = false;
    }
}
