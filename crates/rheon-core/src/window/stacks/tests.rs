//! Which rows a window holds, and at what weight, whatever it does to hold
//! them. The sums here are the rows themselves, so a row held twice, lost, or
//! at another's decay shows as itself. [`Snapshots`], which holds a window
//! as the rows before it, is the second opinion on every read.

use super::*;

/// Rows by name, each with its weight: exact, since every factor is a power
/// of two.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
struct Rows {
    ids: Vec<f64>,
    w: Vec<f64>,
}

crate::pack_fields!(Rows { ids, w });

impl Footprint for Rows {
    fn footprint(&self) -> usize {
        10
    }
}

impl Rows {
    fn one(id: f64, w: f64) -> Self {
        Self {
            ids: vec![id],
            w: vec![w],
        }
    }

    fn scaled(&self, f: f64) -> Self {
        Self {
            ids: self.ids.clone(),
            w: self.w.iter().map(|w| w * f).collect(),
        }
    }

    fn sorted(&self) -> Vec<(u64, f64)> {
        let mut v: Vec<(u64, f64)> = self
            .ids
            .iter()
            .zip(&self.w)
            .map(|(&i, &w)| (i as u64, w))
            .collect();
        v.sort_by_key(|r| r.0);
        v
    }
}

impl Aggregate for Rows {
    fn pool_in(&mut self, other: &Self, f: &[f64], _: bool) {
        for id in &other.ids {
            assert!(!self.ids.contains(id), "row {id} is held twice");
        }
        let other = other.scaled(f[0]);
        self.ids.extend(other.ids);
        self.w.extend(other.w);
    }

    fn emptied(&self) -> Self {
        Self::default()
    }
}

struct LiveRows<'a> {
    rows: &'a mut Rows,
    row: Rows,
    lam: f64,
}

impl Live<Rows> for LiveRows<'_> {
    fn row(&self) -> impl Offer<Rows> + '_ {
        self.row.clone()
    }

    fn sums(&self) -> Rows {
        self.rows.scaled(self.lam)
    }

    fn clear(&mut self) {
        *self.rows = Rows::default();
    }
}

/// One window both ways: `new` beside its live rows, `old` beside every row.
struct Pair {
    new: Stacks<Rows>,
    live: Rows,
    clock: f64,
    old: Snapshots<Rows>,
    all: Rows,
    old_clock: f64,
    now: f64,
    next: f64,
    kept: Closed<Rows>,
}

impl Pair {
    fn new(window: f64, cadence: Cadence, closed: WindowClosed) -> Self {
        let mut new = Stacks::with_cadence(window, cadence).unwrap();
        let mut old = Snapshots::with_cadence(window, cadence).unwrap();
        new.set_closed(closed);
        old.set_closed(closed);
        Self {
            new,
            live: Rows::default(),
            clock: 0.0,
            old,
            all: Rows::default(),
            old_clock: 0.0,
            now: 0.0,
            next: 0.0,
            kept: Closed::default(),
        }
    }

    fn read(&mut self, t: f64) {
        let stamp = Stamp::from(t);
        let (copy, inside) = self.new.cut_copy_at(stamp);
        let none = Rows::default();
        let copied = held(
            &copy,
            if inside { &self.live } else { &none },
            &mut Closed::default(),
        );
        let key = self.new.cut_key_at(stamp);
        assert!(self.new.cut_holds(stamp, &key));
        assert_eq!(key, self.old.cut_key_at(stamp), "at {t}");
        let (starts, live) = (self.new.reads_live_at(stamp), self.live.clone());
        let moved = self.new.settle(
            stamp,
            &mut LiveRows {
                rows: &mut self.live,
                row: Rows::default(),
                lam: 1.0,
            },
        );
        // A model that holds rows back is told where its sums start again.
        let cleared = self.live != live;
        assert!(starts || !cleared, "at {t}: cleared unannounced");
        assert!(!starts || cleared || live == Rows::default(), "at {t}");
        let all = self.all.clone();
        assert_eq!(moved, self.old.settle(stamp, self.old_clock, || all));
        self.now = t;
        self.check();
        assert_eq!(copied, self.held(), "a copy read at {t}");
    }

    fn learn(&mut self, t: f64, lam: f64) {
        let id = self.next;
        self.next += 1.0;
        let w = [1.0, 0.5, 4.0][id as usize % 3];
        let d = t - self.now;
        self.new.stamp_next(Stamp::from(t));
        self.old.stamp_next(Stamp::from(t));
        let late = self.new.next_is_late();
        assert_eq!(late, self.old.next_is_late(), "at {t}");
        let lam = if late { 1.0 } else { lam };
        let mut live = LiveRows {
            rows: &mut self.live,
            row: Rows::one(id, w),
            lam,
        };
        let went = if late {
            self.old.absorb_late(&[lam], |s, f| {
                s.pool_in(&Rows::one(id, w / f[0]), &[1.0], false);
            });
            self.new.absorb_late(
                &[lam],
                &mut live,
                |_| None,
                |s, f, _| {
                    s.pool_in(&Rows::one(id, w / f[0]), &[1.0], false);
                },
            )
        } else {
            let all = self.all.scaled(lam);
            self.old
                .learn_decayed(&mut self.old_clock, d, &[lam], || all);
            self.new.learn(&mut self.clock, d, &[lam], &mut live);
            self.now = t;
            Late::Live { first: false }
        };
        self.all = self.all.scaled(lam);
        self.all.pool_in(&Rows::one(id, w), &[1.0], false);
        self.live = self.live.scaled(lam);
        if matches!(went, Late::Live { .. }) {
            self.live.pool_in(&Rows::one(id, w), &[1.0], false);
        }
        self.check();
    }

    fn held(&mut self) -> Vec<(u64, f64)> {
        held(&self.new, &self.live, &mut self.kept)
    }

    /// The rows the old window holds: every one, less those before its cut.
    fn check(&mut self) {
        let got = self.held();
        let mut want = self.all.sorted();
        if self.old.is_emptied() {
            want.clear();
        } else if let Some((f, before)) =
            self.old.cut(self.old_clock, crate::Decay::Halflife(1.0), 0)
        {
            let gone = before.scaled(f).sorted();
            want.retain(|r| !gone.contains(r));
        }
        assert_eq!(
            got, want,
            "after {} rows, at {}: {:?} {:?}",
            self.next, self.now, self.new, self.old
        );
        assert_eq!(self.new.is_emptied(), self.old.is_emptied());
        assert_eq!(self.new.cadence(), self.old.cadence());
        assert_eq!(self.clock, self.old_clock);
        assert!(self.new.is_whole(), "{:?}", self.new);
        assert_eq!(self.new.bytes(), self.new.limit.held);
        if !self.old.is_emptied() {
            assert_eq!(self.new.len(), self.old.len());
            assert_eq!(self.new.boundary_stamp(), self.old.boundary_stamp());
            assert_eq!(self.new.bytes(), self.old.bytes());
        }
    }
}

fn held(s: &Stacks<Rows>, live: &Rows, kept: &mut Closed<Rows>) -> Vec<(u64, f64)> {
    let mut out = live.clone();
    if let Some((f, older)) = s.closed(kept) {
        out.pool_in(older, &f[..1], true);
    }
    let (front, run) = s.parts();
    let mut parts = live.clone();
    let mut f_run = 1.0;
    if let Some((r, f)) = run {
        parts.pool_in(r, &f[..1], true);
        f_run = f[0];
    }
    if let Some((r, f)) = front {
        parts.pool_in(r, &[f[0] * f_run], true);
    }
    assert_eq!(parts.sorted(), out.sorted(), "the parts are the whole");
    out.sorted()
}

fn cadences() -> Vec<Cadence> {
    vec![
        Cadence::of(None, None),
        Cadence::of(None, Some(2)),
        Cadence::of(None, Some(5)),
        Cadence::of(Some(3.0), None),
        Cadence::of(Some(2.0), Some(4)),
    ]
}

/// Streams of rows, reads between them, ties, gaps, late rows, budgets that
/// come and go, and saved states, over every cadence and both edges.
#[test]
fn a_window_holds_the_rows_the_subtraction_holds_at_their_weights() {
    let mut seen = [0usize; 6];
    for (c, cadence) in cadences().into_iter().enumerate() {
        for closed in [WindowClosed::Right, WindowClosed::Both] {
            for seed in 0..60u64 {
                let mut rng = crate::SplitMix64::new(seed * 10 + c as u64);
                let mut draw = |n: u64| rng.next_u64() % n;
                let mut p = Pair::new(8.0, cadence, closed);
                let mut t = 0.0;
                for _ in 0..120 {
                    match draw(20) {
                        0..=11 => {
                            t += [0.0, 1.0, 1.0, 2.0][draw(4) as usize];
                            p.read(t);
                            p.learn(t, [1.0, 0.5][draw(2) as usize]);
                        }
                        12 => {
                            t += [6.0, 8.0, 9.0, 30.0][draw(4) as usize];
                            p.read(t);
                            seen[0] += usize::from(p.new.is_emptied());
                        }
                        13 => {
                            t += 1.0;
                            p.read(t);
                        }
                        14..=16 if p.next > 0.0 => {
                            // Late, and still inside the window.
                            let back = draw(7) as f64;
                            p.learn(t - back, 1.0);
                            seen[1] += 1;
                        }
                        17 if draw(3) == 0 => {
                            let budget = (draw(2) == 0).then(|| {
                                WindowBudget::Thin((25.0 + 10.0 * draw(5) as f64) / 1_048_576.0)
                            });
                            p.old.set_budget(budget);
                            p.new.set_budget(
                                budget,
                                &mut LiveRows {
                                    rows: &mut p.live,
                                    row: Rows::default(),
                                    lam: 1.0,
                                },
                            );
                            p.check();
                            seen[2] += 1;
                        }
                        18 => {
                            let bytes = rmp_serde::to_vec_named(&p.new).unwrap();
                            let back: Stacks<Rows> = rmp_serde::from_slice(&bytes).unwrap();
                            assert_eq!(back, p.new);
                            assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), bytes);
                            let limit = p.new.limit.clone();
                            p.new = back;
                            p.new.limit = limit;
                            p.kept = Closed::default();
                            p.check();
                        }
                        _ => {}
                    }
                    seen[3] += usize::from(!p.new.front.is_empty());
                    seen[4] += usize::from(p.new.run.is_some() && !p.new.front.is_empty());
                    seen[5] += usize::from(p.new.each_row());
                }
            }
        }
    }
    assert!(seen.iter().all(|&n| n > 200), "{seen:?}");
}

/// A row does at most two poolings of its own, and the turn-overs one a block
/// over the stream.
#[test]
fn the_window_turns_over_once_a_block() {
    let mut p = Pair::new(50.0, Cadence::of(None, None), WindowClosed::Right);
    let mut turns = 0;
    for i in 0..500 {
        let before = p.new.front.len();
        p.read(f64::from(i));
        p.learn(f64::from(i), 1.0);
        turns += usize::from(p.new.front.len() > before);
    }
    assert_eq!(turns, 9);
}

/// A state saved before the stacks: each snapshot, the rows before it,
/// becomes the rows from it on, and the window goes on as one never saved.
#[test]
fn a_ring_of_prefixes_converts_to_the_window_it_was() {
    for cadence in cadences() {
        for rows in [1, 3, 9, 40] {
            let mut p = Pair::new(8.0, cadence, WindowClosed::Right);
            for i in 0..rows {
                p.read(f64::from(i));
                p.learn(f64::from(i), 0.5);
            }
            let bytes = rmp_serde::to_vec_named(&p.old).unwrap();
            let mut new: Stacks<Rows> = rmp_serde::from_slice(&bytes).unwrap();
            assert!(new.is_of_prefixes());
            assert_eq!(new.prefixes().count(), p.old.len());
            let all = p.all.clone();
            new.convert(1, 0, |_, f, old, _| {
                let gone = old.scaled(f.unwrap()[0]).sorted();
                let mut left = Rows::default();
                for (i, w) in all.sorted() {
                    if !gone.contains(&(i, w)) {
                        left.pool_in(&Rows::one(i as f64, w), &[1.0], false);
                    }
                }
                left
            });
            assert!(!new.is_of_prefixes());
            p.new = new;
            p.live = Rows::default();
            p.kept = Closed::default();
            p.check();
            for i in rows..rows + 40 {
                p.read(f64::from(i));
                p.learn(f64::from(i), 0.5);
            }
        }
    }
}

#[test]
fn a_damaged_count_of_older_entries_is_refused() {
    let mut p = Pair::new(8.0, Cadence::of(None, None), WindowClosed::Right);
    for i in 0..20 {
        p.learn(f64::from(i), 1.0);
    }
    let bytes = rmp_serde::to_vec_named(&p.new).unwrap();
    let mut v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    if let rmpv::Value::Map(m) = &mut v {
        for (k, v) in m {
            if k.as_str() == Some("front") {
                *v = 1000.into();
            }
        }
    }
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &v).unwrap();
    let err = rmp_serde::from_slice::<Stacks<Rows>>(&bytes).unwrap_err();
    assert!(err.to_string().contains("1000"), "{err}");
}

/// Moments pooled in the blocks' own words are those pooled through the
/// structs, to the bit: rows alone and sums, a row of weight 0, a column
/// whose means part by a rounding, the heavier side either, and a block of
/// another shape among them, which goes through the structs.
#[test]
fn moments_pooled_in_place_are_those_pooled_as_structs() {
    use super::super::flat::{IN_PLACE, Ring, Stack};
    use crate::LowerTriangle;
    use crate::window::Moments;
    let mut g = crate::SplitMix64::new(1205);
    for k in (1..=20).chain([33]) {
        for prior in [None, Some(1.0)] {
            let mut ring = Ring::<Moments>::new();
            let mut want: Vec<Entry<Moments>> = Vec::new();
            let mut decay = Products::ones(1);
            let mut blocks = Vec::new();
            for i in 0..24 {
                decay.take(&[0.7 + 0.3 * g.uniform()]);
                let mut m: Vec<f64> = (0..k).map(|_| g.uniform() - 0.5).collect();
                m[0] = 1e9 * (1.0 + f64::EPSILON * (i % 3) as f64);
                let sums = i % 7 == 3;
                let (mut c, mut m_lo) = (LowerTriangle::default(), Vec::new());
                if sums {
                    m_lo = (0..k).map(|_| 1e-17 * (g.uniform() - 0.5)).collect();
                    c = LowerTriangle::zeros(k);
                    c.packed_mut().iter_mut().for_each(|v| *v = g.uniform());
                }
                let w = match i % 6 {
                    1 => 0.0,
                    2 => 40.0,
                    _ => 0.1 + g.uniform(),
                };
                blocks.push(Entry {
                    clock: i as f64,
                    stamp: Stamp::from(i as f64),
                    decay,
                    snap: Moments {
                        w,
                        m,
                        m_lo,
                        c,
                        rows: Some(if sums { 9 } else { u64::from(w > 0.0) }),
                        q: Some(w * w / if sums { 9.0 } else { 1.0 }),
                        ql: None,
                        // One block without its first row's share.
                        prior: prior.filter(|_| i != 11),
                    },
                });
            }
            blocks.iter().for_each(|e| ring.push_back(e.clone()));
            let mut sums: Option<Moments> = None;
            for e in blocks.iter().rev() {
                let acc = sums.get_or_insert_with(|| e.snap.emptied());
                let (f, n) = decay.factors(e.decay);
                acc.pool_in(&e.snap, &f[..n], true);
                want.push(Entry {
                    snap: acc.clone(),
                    decay,
                    ..e.clone()
                });
            }
            let before = IN_PLACE.get();
            let mut stack = Stack::<Moments>::new();
            stack.build(&mut ring, decay);
            assert!(ring.is_empty());
            let placed = IN_PLACE.get() - before;
            // The first and the last go through the structs, and with a
            // prior the odd block and all after it, which lost the share.
            let through = if prior.is_none() { 22 } else { 11 };
            assert!(placed >= through, "{placed} in place at {k}");
            let got: Vec<_> = stack.entries().collect();
            want.reverse();
            assert_eq!(got, want, "{k} features");
        }
    }
}

/// A model whose blocks count nine bytes each.
struct OfNine;

impl Live<Bytes> for OfNine {
    fn row(&self) -> impl Offer<Bytes> + '_ {
        Bytes(9)
    }

    fn sums(&self) -> Bytes {
        Bytes(9)
    }

    fn clear(&mut self) {}
}

/// A window full to its budget in a state saved before the stacks counts
/// more once converted. Its load refuses and thins nothing, saved and loaded
/// again as well, and a block past the room it was converted to is refused,
/// or thins it to the budget. A budget it did not fit as it was
/// saved, or a smaller one later, holds from the load.
#[test]
fn a_converted_window_keeps_the_room_it_was_loaded_with() {
    type Budget = fn(f64) -> WindowBudget;
    let mib = |bytes: usize| bytes as f64 / (1024.0 * 1024.0);
    let cadence = Cadence::of(None, None);
    let mut old = Snapshots::with_cadence(100.0, cadence).unwrap();
    let mut clock = 0.0;
    for _ in 0..8 {
        old.learn(&mut clock, 1.0, || Bytes(8));
    }
    let bytes = rmp_serde::to_vec_named(&old).unwrap();
    let loaded = || {
        let mut s: Stacks<Bytes> = rmp_serde::from_slice(&bytes).unwrap();
        s.convert(0, 0, |_, _, _, _| Bytes(9));
        s
    };
    let (was, held) = (old.bytes(), loaded().bytes());
    assert_eq!((was, held), (64, 72));
    for (budget, refuses) in [
        (WindowBudget::Refuse as Budget, true),
        (WindowBudget::Thin as Budget, false),
    ] {
        let live = &mut OfNine;
        // To the byte: it fitted as it was saved, or it did not.
        let mut s = loaded();
        s.set_budget(Some(budget(mib(was))), live);
        assert_eq!((s.over_budget(), s.len()), (None, 8));
        let mut short = loaded();
        short.set_budget(Some(budget(mib(was - 1))), live);
        assert_eq!(short.over_budget().is_some(), refuses);
        assert_eq!(short.len() == 8, refuses, "{}", short.len());

        // Saved and loaded, under the same budget, a larger and a smaller.
        let saved = rmp_serde::to_vec_named(&s).unwrap();
        let again = |bytes: usize| {
            let mut s: Stacks<Bytes> = rmp_serde::from_slice(&saved).unwrap();
            s.set_budget(Some(budget(mib(bytes))), &mut OfNine);
            s
        };
        assert!(again(was) == s);
        assert_eq!((again(was).over_budget(), again(was).len()), (None, 8));
        assert_eq!((again(held).over_budget(), again(held).len()), (None, 8));
        assert_eq!(again(was - 1).over_budget().is_some(), refuses);
        assert_eq!(again(was - 1).len() == 8, refuses);

        // Full to its room, it has none for a ninth block.
        assert!(s.limit.could_refuse(1, 1) == refuses);
        assert!(!s.limit.could_refuse(0, 1));
        s.learn(&mut 8.0, 1.0, &[], live);
        assert_eq!(s.over_budget().is_some(), refuses);
        assert_eq!(s.len() == 8, refuses, "{}", s.len());
        // Thinned, it is under the budget itself, and has no other room.
        assert_eq!(s.room.is_some(), refuses);
        assert!(refuses || s.bytes() <= was);
    }
}

/// Sums of a fixed shape: a weight, which a row reads, and words it does
/// not. `COUNTS` says whether a stack may leave the second undecoded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Sums<const COUNTS: bool> {
    w: f64,
    s: Vec<f64>,
}

impl<const COUNTS: bool> super::super::Pack for Sums<COUNTS> {
    const COUNTS: bool = COUNTS;

    fn pack(&self, out: &mut super::super::Packer) {
        self.w.pack(out);
        self.s.pack(out);
    }

    fn unpack(from: &mut super::super::Unpacker<'_>) -> Self {
        Self {
            w: f64::unpack(from),
            s: Vec::unpack(from),
        }
    }

    fn refill(&mut self, from: &mut super::super::Unpacker<'_>) {
        self.w.refill(from);
        self.s.refill(from);
    }

    fn refill_counts(&mut self, from: &mut super::super::Unpacker<'_>) {
        if COUNTS {
            self.w.refill(from);
            super::super::pass(&mut self.s, from);
        } else {
            self.refill(from);
        }
    }
}

impl<const COUNTS: bool> Footprint for Sums<COUNTS> {
    fn footprint(&self) -> usize {
        8 + 8 * self.s.len()
    }
}

impl<const COUNTS: bool> Aggregate for Sums<COUNTS> {
    fn pool_in(&mut self, other: &Self, f: &[f64], _: bool) {
        self.w += f[0] * other.w;
        for (s, o) in self.s.iter_mut().zip(&other.s) {
            *s += f[0] * o;
        }
    }

    fn emptied(&self) -> Self {
        Self {
            w: 0.0,
            s: vec![0.0; self.s.len()],
        }
    }
}

struct LiveSums<'a, const COUNTS: bool> {
    sums: &'a mut Sums<COUNTS>,
    row: Sums<COUNTS>,
    lam: f64,
}

impl<const COUNTS: bool> Live<Sums<COUNTS>> for LiveSums<'_, COUNTS> {
    fn row(&self) -> impl Offer<Sums<COUNTS>> + '_ {
        self.row.clone()
    }

    fn sums(&self) -> Sums<COUNTS> {
        let mut out = self.row.emptied();
        out.pool_in(self.sums, &[self.lam], true);
        out
    }

    fn clear(&mut self) {
        *self.sums = self.sums.emptied();
    }
}

/// Everything a stream of `cadence` reads, and how many reads found the
/// front's top with its counts alone decoded.
fn sums_read<const COUNTS: bool>(
    cadence: Cadence,
    k: usize,
    seed: u64,
) -> (Vec<u64>, usize, String) {
    let mut rng = crate::SplitMix64::new(seed);
    let mut draw = |n: u64| rng.next_u64() % n;
    let mut win = Stacks::<Sums<COUNTS>>::with_cadence(30.0, cadence).unwrap();
    let none = Sums {
        w: 0.0,
        s: vec![0.0; k],
    };
    let mut live = none.clone();
    let (mut clock, mut t) = (0.0, 0.0);
    let (mut kept, mut out, mut light) = (Closed::default(), Vec::new(), 0);
    let note = |s: &Sums<COUNTS>, f: [f64; 2], out: &mut Vec<u64>| {
        out.extend([s.w, f[0]].map(f64::to_bits));
        out.extend(s.s.iter().map(|v| v.to_bits()));
    };
    for i in 0..400u64 {
        let d = if draw(60) == 0 {
            40.0
        } else {
            [1.0, 1.0, 0.5, 0.0][draw(4) as usize]
        };
        let late = i > 3 && draw(6) == 0;
        if !late {
            t += d;
        }
        let at = if late { t - draw(6) as f64 } else { t };
        let row = Sums {
            w: 1.0 + draw(3) as f64,
            s: (0..k).map(|_| draw(1000) as f64 / 7.0).collect(),
        };
        let lam = if late { 1.0 } else { 0.9 };
        let mut of = LiveSums {
            sums: &mut live,
            row: none.clone(),
            lam: 1.0,
        };
        if !late {
            win.settle(Stamp::from(t), &mut of);
        }
        // A read of the counts alone, as most rows make.
        light += usize::from(!win.front.top_is_whole());
        let (front, run) = win.parts();
        for (s, f) in [front, run].into_iter().flatten() {
            out.extend([s.w, f[0]].map(f64::to_bits));
        }
        match draw(12) {
            0..=2 => {
                for _ in 0..2 {
                    if let Some((f, s)) = win.closed(&mut kept) {
                        note(s, f, &mut out);
                    }
                }
            }
            3 => {
                let ahead = Stamp::from(t + draw(31) as f64);
                let (copy, _) = win.cut_copy_at(ahead);
                if let Some((f, s)) = copy.closed(&mut kept) {
                    note(s, f, &mut out);
                }
            }
            4 => win = win.clone(),
            5 => {
                let bytes = rmp_serde::to_vec_named(&win).unwrap();
                win = rmp_serde::from_slice(&bytes).unwrap();
                assert!(win == rmp_serde::from_slice(&bytes).unwrap());
            }
            6 if draw(4) == 0 => {
                let mib = win.bytes() as f64 * 0.7 / 1_048_576.0;
                let mut of = LiveSums {
                    sums: &mut live,
                    row: none.clone(),
                    lam: 1.0,
                };
                win.set_budget(Some(WindowBudget::Thin(mib)), &mut of);
                win.set_budget(None, &mut of);
            }
            _ => {}
        }
        win.stamp_next(Stamp::from(at));
        let went = if win.next_is_late() {
            let mut of = LiveSums {
                sums: &mut live,
                row: row.clone(),
                lam: 1.0,
            };
            win.absorb_late(
                &[1.0],
                &mut of,
                |_| None,
                |s, f, _| s.pool_in(&row, &[1.0 / f[0]], false),
            )
        } else {
            let mut of = LiveSums {
                sums: &mut live,
                row: row.clone(),
                lam,
            };
            win.learn(&mut clock, if late { 0.0 } else { d }, &[lam], &mut of);
            live = {
                let mut s = none.clone();
                s.pool_in(&live, &[lam], true);
                s
            };
            Late::Live { first: false }
        };
        if matches!(went, Late::Live { .. }) {
            live.pool_in(&row, &[1.0], false);
        }
        assert_eq!(win.bytes(), win.limit.held, "row {i}");
        for e in win.front.entries() {
            note(&e.snap, [e.clock, 0.0], &mut out);
        }
        for i in 0..win.front.len() {
            note(&win.front.nth_entry(i).unwrap().snap, [0.0; 2], &mut out);
        }
    }
    (out, light, format!("{win:?}"))
}

/// A stack that decodes its top's counts alone reads, copies, edits and
/// saves what one that decodes the whole of it does, to the bit.
#[test]
fn a_top_decoded_in_part_is_the_entry_it_is() {
    for (c, cadence) in cadences().into_iter().enumerate() {
        let mut in_part = 0;
        for seed in 0..40 {
            for k in [1, 40] {
                let seed = 100 * c as u64 + seed;
                let (got, light, held) = sums_read::<true>(cadence, k, seed);
                let (want, whole, kept) = sums_read::<false>(cadence, k, seed);
                assert!(got == want && held == kept, "{cadence:?} {k} {seed}");
                assert_eq!(whole, 0);
                in_part += light;
            }
        }
        assert!(in_part > 10, "{cadence:?}: {in_part}");
    }
}
