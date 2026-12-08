//! The rows held for their labels, and per model instance the record of
//! what each was scored with, kept so that neither costs a walk nor a heap
//! allocation a row (tasks 600 and 659).
//!
//! - **A running count of their bytes** (task 600): each container adds a
//!   row's bytes when it takes the row and takes them off when it gives the
//!   row up, by the same sum [`Stream::held_row_bytes`] once walked every
//!   held row for, several times a chunk a group once a cap was given. A
//!   debug build holds the count equal to that walk at every read.
//! - **A slab** (task 659): the rows sit in slots of a `Vec` that never
//!   moves them, and their order is a deque of four-byte slot numbers, so a
//!   row placed by its label time under `label_clock` shifts slot numbers,
//!   not ~200-byte rows, and a released row's slot is the next held row's.
//! - **A pool** (task 659): a released row's features and targets, and a
//!   released record, go back to their container once their run is done,
//!   and the next row held takes them, where each held row allocated its
//!   own. A vector is taken only at exactly the capacity a fresh one would
//!   have, so the count reads what it read with fresh vectors, and the pool
//!   keeps no more vectors than rows are held, so it never holds more than
//!   the held rows' own vectors again.
//!
//! Neither the count, the slab's free slots nor the pool is written: a
//! state file holds the rows in order and the records per instance in
//! order, the bytes it always held, and a load recounts.

use std::collections::VecDeque;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::label_delay::PendingRow;

/// What one held row counts for in [`super::Stream::held_row_bytes`]: the
/// row and its two vectors at their capacities.
#[inline]
pub fn row_bytes(r: &PendingRow) -> u64 {
    (std::mem::size_of::<PendingRow>() + 8 * r.xs.capacity() + 16 * r.ys.capacity()) as u64
}

/// What one record of a held row's scored prediction counts for in
/// [`super::Stream::held_row_bytes`].
#[inline]
pub fn record_bytes(p: &Vec<f64>) -> u64 {
    (std::mem::size_of::<Vec<f64>>() + 8 * p.capacity()) as u64
}

/// A vector of exactly `len` capacity, empty: one from `pool` where it
/// has that capacity, which a fresh one of `len` elements has, so a row
/// held from the pool counts what a fresh row counts.
fn take_exact<T>(pool: &mut Vec<Vec<T>>, len: usize) -> Vec<T> {
    match pool.pop() {
        Some(mut v) if v.capacity() == len => {
            v.clear();
            v
        }
        _ => Vec::with_capacity(len),
    }
}

/// Keep `v` in `pool` while it holds fewer than `keep` vectors.
fn give<T>(pool: &mut Vec<Vec<T>>, keep: usize, mut v: Vec<T>) {
    if pool.len() < keep && v.capacity() > 0 {
        v.clear();
        pool.push(v);
    }
}

/// The rows a stream holds for their labels, in their order (released
/// from the front), with their bytes counted as they come and go.
#[derive(Default)]
pub struct HeldRows {
    /// The rows, each in a slot that does not move while it is held;
    /// `None` in a free slot.
    slab: Vec<Option<PendingRow>>,
    /// The free slots, the next row held taking the last.
    free: Vec<u32>,
    /// The held rows' slots, in their order.
    order: VecDeque<u32>,
    /// [`row_bytes`] summed over the rows held.
    bytes: u64,
    /// Released rows' features and targets, for the next rows held: never
    /// more of each than rows are held.
    xs_pool: Vec<Vec<f64>>,
    ys_pool: Vec<Vec<Option<f64>>>,
}

impl HeldRows {
    /// The rows held.
    #[inline]
    pub fn len(&self) -> usize {
        self.order.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// The bytes the rows held count for, without the records of their
    /// predictions ([`HeldPreds::bytes`]): kept, not walked.
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// [`Self::bytes`] by a walk of every row held: what a debug build and
    /// the tests hold the count to.
    pub fn walked_bytes(&self) -> u64 {
        self.iter().map(row_bytes).fold(0, u64::saturating_add)
    }

    /// Count the rows' bytes afresh: after a load's repair has changed a
    /// row's vectors in place.
    pub fn recount(&mut self) {
        self.bytes = self.walked_bytes();
    }

    #[inline]
    fn row(&self, slot: u32) -> &PendingRow {
        self.slab[slot as usize]
            .as_ref()
            .expect("a held row's slot")
    }

    /// The row `at` places from the front.
    #[inline]
    pub fn get(&self, at: usize) -> Option<&PendingRow> {
        self.order.get(at).map(|&s| self.row(s))
    }

    /// The row `at` places from the front, to change in place. A change to
    /// the capacity of its vectors must be followed by [`Self::recount`].
    #[inline]
    pub fn get_mut(&mut self, at: usize) -> Option<&mut PendingRow> {
        let slot = *self.order.get(at)?;
        self.slab[slot as usize].as_mut()
    }

    #[inline]
    pub fn front(&self) -> Option<&PendingRow> {
        self.get(0)
    }

    /// The rows held, front first.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &PendingRow> + ExactSizeIterator + '_ {
        self.order.iter().map(|&s| self.row(s))
    }

    /// [`VecDeque::partition_point`] over the rows held.
    pub fn partition_point(&self, mut pred: impl FnMut(&PendingRow) -> bool) -> usize {
        self.order.partition_point(|&s| pred(self.row(s)))
    }

    /// Put `row` in a slot and count it.
    fn place(&mut self, row: PendingRow) -> u32 {
        self.bytes = self.bytes.saturating_add(row_bytes(&row));
        match self.free.pop() {
            Some(slot) => {
                self.slab[slot as usize] = Some(row);
                slot
            }
            None => {
                let slot =
                    u32::try_from(self.slab.len()).expect("fewer than 2^32 rows held in one group");
                self.slab.push(Some(row));
                slot
            }
        }
    }

    /// Take the row out of `slot` and stop counting it.
    fn unplace(&mut self, slot: u32) -> PendingRow {
        let row = self.slab[slot as usize].take().expect("a held row's slot");
        self.free.push(slot);
        self.bytes = self.bytes.saturating_sub(row_bytes(&row));
        row
    }

    pub fn push_back(&mut self, row: PendingRow) {
        let slot = self.place(row);
        self.order.push_back(slot);
    }

    /// Hold `row` `at` places from the front.
    pub fn insert(&mut self, at: usize, row: PendingRow) {
        let slot = self.place(row);
        self.order.insert(at, slot);
    }

    pub fn pop_front(&mut self) -> Option<PendingRow> {
        let slot = self.order.pop_front()?;
        Some(self.unplace(slot))
    }

    /// [`VecDeque::pop_front_if`] over the rows held.
    pub fn pop_front_if(&mut self, pred: impl FnOnce(&PendingRow) -> bool) -> Option<PendingRow> {
        if pred(self.front()?) {
            self.pop_front()
        } else {
            None
        }
    }

    /// Give up the row `at` places from the front, its vectors kept for
    /// the next row held.
    pub fn remove(&mut self, at: usize) {
        if let Some(slot) = self.order.remove(at) {
            let row = self.unplace(slot);
            self.recycle(std::iter::once(row));
        }
    }

    /// Give up every row held (a clock reset), and the pool with them: no
    /// row is held for its vectors to be kept for.
    pub fn clear(&mut self) {
        self.slab.clear();
        self.free.clear();
        self.order.clear();
        self.bytes = 0;
        self.xs_pool.clear();
        self.ys_pool.clear();
    }

    /// Keep the vectors of `rows`, released and done with, for the next
    /// rows held, never more of each than rows are held now.
    pub fn recycle(&mut self, rows: impl IntoIterator<Item = PendingRow>) {
        let keep = self.len();
        self.xs_pool.truncate(keep);
        self.ys_pool.truncate(keep);
        for r in rows {
            if self.xs_pool.len() >= keep && self.ys_pool.len() >= keep {
                break;
            }
            give(&mut self.xs_pool, keep, r.xs);
            give(&mut self.ys_pool, keep, r.ys);
        }
    }

    /// An empty vector of exactly `len` capacity for a held row's features.
    #[inline]
    pub fn take_xs(&mut self, len: usize) -> Vec<f64> {
        take_exact(&mut self.xs_pool, len)
    }

    /// An empty vector of exactly `len` capacity for a held row's targets.
    #[inline]
    pub fn take_ys(&mut self, len: usize) -> Vec<Option<f64>> {
        take_exact(&mut self.ys_pool, len)
    }
}

impl FromIterator<PendingRow> for HeldRows {
    fn from_iter<I: IntoIterator<Item = PendingRow>>(rows: I) -> Self {
        let mut held = HeldRows::default();
        for r in rows {
            held.push_back(r);
        }
        held
    }
}

/// A copy holds the rows, in order and counted, and no pool.
impl Clone for HeldRows {
    fn clone(&self) -> Self {
        self.iter().cloned().collect()
    }
}

impl PartialEq for HeldRows {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl std::fmt::Debug for HeldRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl std::ops::Index<usize> for HeldRows {
    type Output = PendingRow;
    fn index(&self, at: usize) -> &PendingRow {
        self.get(at).expect("a held row")
    }
}

impl std::ops::IndexMut<usize> for HeldRows {
    fn index_mut(&mut self, at: usize) -> &mut PendingRow {
        self.get_mut(at).expect("a held row")
    }
}

/// Written as the sequence of rows a `VecDeque` writes.
impl Serialize for HeldRows {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(self.iter())
    }
}

impl<'de> Deserialize<'de> for HeldRows {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(VecDeque::<PendingRow>::deserialize(d)?
            .into_iter()
            .collect())
    }
}

/// One model instance's records of what each held row was scored with, in
/// the rows' order, with their bytes counted as they come and go.
#[derive(Default)]
pub struct HeldPreds {
    q: VecDeque<Vec<f64>>,
    /// [`record_bytes`] summed over `q`.
    bytes: u64,
    /// Released records, for the next rows held: never more than records
    /// are held.
    pool: Vec<Vec<f64>>,
}

impl HeldPreds {
    #[inline]
    pub fn len(&self) -> usize {
        self.q.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.q.is_empty()
    }

    /// The bytes the records count for: kept, not walked.
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// [`Self::bytes`] by a walk of every record.
    pub fn walked_bytes(&self) -> u64 {
        self.q.iter().map(record_bytes).fold(0, u64::saturating_add)
    }

    #[inline]
    pub fn front(&self) -> Option<&Vec<f64>> {
        self.q.front()
    }

    pub fn iter(&self) -> std::collections::vec_deque::Iter<'_, Vec<f64>> {
        self.q.iter()
    }

    pub fn push_back(&mut self, record: Vec<f64>) {
        self.bytes = self.bytes.saturating_add(record_bytes(&record));
        self.q.push_back(record);
    }

    pub fn insert(&mut self, at: usize, record: Vec<f64>) {
        self.bytes = self.bytes.saturating_add(record_bytes(&record));
        self.q.insert(at, record);
    }

    /// Give up the record `at` places from the front, kept for the next.
    pub fn remove(&mut self, at: usize) {
        if let Some(p) = self.q.remove(at) {
            self.bytes = self.bytes.saturating_sub(record_bytes(&p));
            self.give(p);
        }
    }

    /// The front record, which the caller hands back with [`Self::give`]
    /// once it is read.
    pub fn pop_front(&mut self) -> Option<Vec<f64>> {
        let p = self.q.pop_front()?;
        self.bytes = self.bytes.saturating_sub(record_bytes(&p));
        Some(p)
    }

    /// Give up every record (a clock reset), and the pool with them.
    pub fn clear(&mut self) {
        self.q.clear();
        self.bytes = 0;
        self.pool.clear();
    }

    /// Keep a record read and done with for the next row held, while the
    /// pool holds fewer than records are held.
    #[inline]
    pub fn give(&mut self, p: Vec<f64>) {
        give(&mut self.pool, self.q.len().max(1), p);
    }

    /// An empty record of exactly `len` capacity.
    #[inline]
    pub fn take(&mut self, len: usize) -> Vec<f64> {
        take_exact(&mut self.pool, len)
    }

    /// The records, the count and the pool left empty.
    pub fn take_records(&mut self) -> VecDeque<Vec<f64>> {
        self.bytes = 0;
        self.pool.clear();
        std::mem::take(&mut self.q)
    }
}

impl From<VecDeque<Vec<f64>>> for HeldPreds {
    fn from(q: VecDeque<Vec<f64>>) -> Self {
        let bytes = q.iter().map(record_bytes).fold(0, u64::saturating_add);
        HeldPreds {
            q,
            bytes,
            pool: Vec::new(),
        }
    }
}

/// A copy holds the records, counted at the copies' own capacities, and
/// no pool.
impl Clone for HeldPreds {
    fn clone(&self) -> Self {
        HeldPreds::from(self.q.clone())
    }
}

impl PartialEq for HeldPreds {
    fn eq(&self, other: &Self) -> bool {
        self.q == other.q
    }
}

impl std::fmt::Debug for HeldPreds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.q.fmt(f)
    }
}

/// Written as the `VecDeque` it holds.
impl Serialize for HeldPreds {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.q.serialize(s)
    }
}

impl<'de> Deserialize<'de> for HeldPreds {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(VecDeque::<Vec<f64>>::deserialize(d)?.into())
    }
}
