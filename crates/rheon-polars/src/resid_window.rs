//! The residual spread's window (review 2026-09-12, S1; the user's decision
//! of 2026-09-15).
//!
//! Under a `window` the fit is read from the rows inside it, and `sigma`
//! describes those rows too -- with `zscore`, the drift detector's scale,
//! the conformal band and the ranking of `emit_selected` and
//! `emit_averaged`, which all read it. The spread is the stream's own, one
//! EW mean of squared residuals per slot (`Stream::resid_var`), and its
//! window is kept as the models keep theirs ([`rheon_core::Stacks`]): the
//! stream's own numbers are of the newest rows, and the sums of the older
//! ones, row by row, are pooled with them as they are read,
//!
//! ```text
//! W = W₁ + W₂        S = (W₁ S₁ + W₂ S₂) / W
//! ```
//!
//! with nothing ever subtracted, so a residual far off leaves no trace once
//! its row has. The blocks begin on the rows the model learns, with its
//! `window` and its snapshot cadence (`snapshot_every` clock units or
//! `max_rows_between_snapshots` rows, whichever comes first:
//! [`rheon_core::Cadence`], docs/PLAN.md task 162), keyed by the stamps the
//! model's window is keyed by ([`rheon_core::Stamp`], task 175); and it is
//! read before the row, where the model reads its window, at the row's own
//! stamp ([`ResidWindow::read_at`], PLAN 688) -- so its boundary is the
//! fit's. A thinning budget, or a coarse cadence that leaves the model's
//! window empty and so begins a block at its next row where this window's
//! cadence does not, can move the two boundaries apart, each still inside
//! the window, which is the promise.

use rheon_core::{
    Aggregate, Cadence, Decay, Footprint, Late, Live, Offer, Packer, Stacks, Stamp, WindowBudget,
    WindowClosed, WindowShadow, truncated_scalar, truncated_scalar_resolved,
};
use serde::{Deserialize, Serialize};

/// The spread of some of the window's rows: per slot, the weight and the mean
/// of the squared residuals, and the count of residuals of positive weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Spread {
    w: Vec<f64>,
    var: Vec<f64>,
    #[serde(default)]
    n: Vec<u64>,
    /// Per slot, 1 where `var` is only rounding, and empty where none is: a
    /// file saved before the window kept its rows' own sums held each as a
    /// difference, which a residual far off had left no digit
    /// ([`ResidWindow::convert`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lost: Vec<u64>,
}

rheon_core::pack_fields!(Spread { w, var, n, lost });

/// The weight and mean of two sets of rows together, the first's weight times
/// `f`: the other's to the bit where one has no weight.
#[inline]
fn pooled((w1, s1): (f64, f64), f: f64, (w2, s2): (f64, f64)) -> (f64, f64) {
    let w1 = f * w1;
    if w1 <= 0.0 {
        return (w2, s2);
    }
    if w2 <= 0.0 {
        return (w1, s1);
    }
    let w = w1 + w2;
    (w, (w1 / w) * s1 + (w2 / w) * s2)
}

impl Aggregate for Spread {
    fn pool_in(&mut self, other: &Self, f: &[f64], _older: bool) {
        let f = f.first().copied().unwrap_or(1.0);
        for s in 0..self.w.len() {
            (self.w[s], self.var[s]) =
                pooled((other.w[s], other.var[s]), f, (self.w[s], self.var[s]));
            self.n[s] += other.n[s];
        }
        if !other.lost.is_empty() {
            self.lost.resize(self.w.len(), 0);
            for (own, &theirs) in self.lost.iter_mut().zip(&other.lost) {
                *own |= theirs;
            }
        }
    }

    fn emptied(&self) -> Self {
        let n = self.w.len();
        Self {
            w: vec![0.0; n],
            var: vec![0.0; n],
            n: vec![0; n],
            lost: Vec::new(),
        }
    }

    fn pool_words(
        out: &mut [f64],
        (newer, of): (&[f64], &[usize]),
        (block, its): (&[f64], &[usize]),
        f: &[f64],
    ) -> bool {
        let &[t, _, _, 0] = of else { return false };
        if of != [t, t, t, 0] || its != of {
            return false;
        }
        let f = f.first().copied().unwrap_or(1.0);
        for s in 0..t {
            (out[s], out[t + s]) = pooled((block[s], block[t + s]), f, (newer[s], newer[t + s]));
            let n = newer[2 * t + s].to_bits() + block[2 * t + s].to_bits();
            out[2 * t + s] = f64::from_bits(n);
        }
        true
    }
}

impl Footprint for Spread {
    fn footprint(&self) -> usize {
        std::mem::size_of_val(self.w.as_slice())
            + std::mem::size_of_val(self.var.as_slice())
            + std::mem::size_of_val(self.n.as_slice())
            + std::mem::size_of_val(self.lost.as_slice())
    }
}

/// One learned row as a block of its own: each finite residual of `resid`
/// once, at `weight`.
#[derive(Clone, Copy)]
struct RowOf<'a> {
    resid: &'a [f64],
    weight: f64,
}

impl RowOf<'_> {
    /// Each slot's weight, square and count.
    fn slots(&self) -> impl Iterator<Item = (f64, f64, u64)> + '_ {
        self.resid.iter().map(|r| {
            if r.is_finite() && self.weight > 0.0 {
                (self.weight, r * r, 1)
            } else {
                (0.0, 0.0, 0)
            }
        })
    }
}

impl Offer<Spread> for RowOf<'_> {
    fn bytes(&self) -> usize {
        ResidWindow::spread_bytes(self.resid.len())
    }

    fn write(&self, out: &mut Packer) {
        let t = self.resid.len();
        out.dim(t);
        self.slots().for_each(|s| out.f64(s.0));
        out.dim(t);
        self.slots().for_each(|s| out.f64(s.1));
        out.dim(t);
        self.slots().for_each(|s| out.word(s.2));
        out.dim(0);
    }

    fn into_snapshot(self) -> Spread {
        Spread {
            w: self.slots().map(|s| s.0).collect(),
            var: self.slots().map(|s| s.1).collect(),
            n: self.slots().map(|s| s.2).collect(),
            lost: Vec::new(),
        }
    }
}

/// The stream's own spread, of the window's newest rows, and the row about to
/// be learned, its step's decay `lam`.
struct LiveOf<'a> {
    w: &'a mut [f64],
    var: &'a mut [f64],
    n: &'a mut [u64],
    row: RowOf<'a>,
    lam: f64,
}

impl Live<Spread> for LiveOf<'_> {
    fn row(&self) -> impl Offer<Spread> + '_ {
        self.row
    }

    fn sums(&self) -> Spread {
        Spread {
            w: self.w.iter().map(|w| w * self.lam).collect(),
            var: self.var.to_vec(),
            n: self.n.to_vec(),
            lost: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.w.fill(0.0);
        self.var.fill(0.0);
        self.n.fill(0);
    }
}

/// One model instance's window (see the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidWindow {
    /// The clock of the last row learned, summed from the deltas.
    clock: f64,
    snaps: Stacks<Spread>,
    /// Per slot, the residuals of positive weight the stream's own spread
    /// holds: the window holds a slot's rows when these and its older sums'
    /// count any, exactly, where a weight aged far enough sticks a few
    /// subnormal steps above 0 (docs/PLAN.md task 217). A row of weight 0 is
    /// not counted (hard rule 9). Sized at the first row.
    #[serde(default)]
    rows: Vec<u64>,
    /// Whether the stream's own spread has left this copy's window
    /// ([`Self::read_at`]).
    #[serde(skip)]
    past: bool,
}

impl ResidWindow {
    /// The model's `window`, snapshot `cadence` and edge `closed`
    /// ([`crate::spec::ModelKind::window_and_cadence`],
    /// [`crate::spec::ModelKind::window_edge`]), so the spread's boundary is
    /// the fit's.
    pub fn new(
        window: f64,
        cadence: Cadence,
        closed: WindowClosed,
        budget: Option<WindowBudget>,
    ) -> Result<Self, String> {
        let mut snaps = Stacks::with_cadence(window, cadence)?;
        snaps.set_closed(closed);
        let mut out = Self {
            clock: 0.0,
            snaps,
            rows: Vec::new(),
            past: false,
        };
        out.set_budget(budget, (&mut [], &mut []));
        Ok(out)
    }

    /// The window beside the stream's own spread `(w, var)` and a row.
    fn beside<'a>(
        &'a mut self,
        (w, var): (&'a mut [f64], &'a mut [f64]),
        row: RowOf<'a>,
        lam: f64,
    ) -> (&'a mut Stacks<Spread>, &'a mut f64, LiveOf<'a>) {
        let live = LiveOf {
            w,
            var,
            n: &mut self.rows,
            row,
            lam,
        };
        (&mut self.snaps, &mut self.clock, live)
    }

    /// The window's older rows, oldest first, each part's weights brought to
    /// the last learned row by its factor.
    fn older(&self) -> impl Iterator<Item = (&Spread, f64)> {
        let (front, run) = self.snaps.parts();
        // The front's factor is to the closed blocks' row where there are
        // any, whose own is to the last learned row's.
        let to = run.map_or(1.0, |(_, f)| f[0]);
        let front = front.map(|(s, f)| (s, f[0] * to));
        front.into_iter().chain(run.map(|(s, f)| (s, f[0])))
    }

    /// Slot `slot`'s mean squared residual inside the window, given the
    /// stream's own weight and mean as they stand before the row; `None` when
    /// no residual of positive weight is inside.
    pub fn inside(&self, slot: usize, w: f64, var: f64) -> Option<f64> {
        let live = if self.past {
            (0.0, 0.0, 0)
        } else {
            (w, var, self.rows.get(slot).copied().unwrap_or(0))
        };
        let (w, var, n) = self.older().fold(live, |(w, var, n), (s, f)| {
            let (w, var) = pooled((s.w[slot], s.var[slot]), f, (w, var));
            (w, var, n + s.n[slot])
        });
        (n > 0 && w > 0.0).then_some(var)
    }

    /// Whether [`Self::inside`]'s value holds rows whose own is only rounding
    /// ([`Spread::lost`]), so that it says nothing of the residuals inside.
    /// The spread of residuals that are truly 0 is one such; the model's
    /// window says which (`stream::pre_row_sigma::lost_into`).
    pub fn unresolved(&self, slot: usize) -> bool {
        self.older()
            .any(|(s, _)| s.n[slot] > 0 && s.lost.get(slot) == Some(&1))
    }

    /// The window a read at `now` reads, where its oldest rows have left it
    /// there (PLAN 688: the window is cut at the row read, as the model's
    /// is). `None` where they are still inside, the copy then being this. A
    /// copy, so a read keeps nothing (hard rule 9): the window itself is
    /// cut as the rows are learned.
    pub fn read_at(&self, now: Stamp) -> Option<Self> {
        if !self.snaps.moves_at(now) {
            return None;
        }
        let (snaps, live) = self.snaps.cut_copy_at(now);
        Some(Self {
            clock: self.clock,
            snaps,
            rows: self.rows.clone(),
            past: !live,
        })
    }

    /// A learned row, before the stream's own spread `(w, var)` folds its
    /// residuals `resid` at `weight`: the clock moves to the row, by `lam`,
    /// the rows no longer inside the window go, at the row's `stamp` -- the
    /// one the model's window was handed -- or the summed clock for `None`,
    /// and the row begins a block where one is due. Whether the stream's own
    /// spread is to fold the residuals: not where sums the window keeps have
    /// taken them.
    pub fn learn(
        &mut self,
        d_clock: f64,
        stamp: Option<Stamp>,
        lam: f64,
        spread: (&mut [f64], &mut [f64]),
        (resid, weight): (&[f64], f64),
    ) -> bool {
        if let Some(stamp) = stamp {
            self.snaps.stamp_next(stamp);
        }
        self.rows.resize(resid.len(), 0);
        let row = RowOf { resid, weight };
        let (snaps, clock, mut live) = self.beside(spread, row, lam);
        let folds = if snaps.next_is_late() {
            Self::absorb_late(snaps, &mut live)
        } else {
            snaps.learn(clock, d_clock, &[lam], &mut live);
            true
        };
        if folds {
            for (n, (_, _, one)) in self.rows.iter_mut().zip(row.slots()) {
                *n += one;
            }
        }
        folds
    }

    /// A late row ([`rheon_core::Stacks::next_is_late`]): under `label_clock`
    /// a row whose label came after younger rows were learned is keyed by its
    /// own time (Fable 2026-12-10, Q3), as the model's window keys it (PLAN
    /// 670), so the window holds its residual exactly while the row is
    /// younger than the window. Out of [`Self::learn`] and cold, so a row
    /// learned in order pays one test.
    #[cold]
    #[inline(never)]
    fn absorb_late(snaps: &mut Stacks<Spread>, live: &mut LiveOf<'_>) -> bool {
        let (row, lam) = (live.row.into_snapshot(), live.lam);
        let went = snaps.absorb_late(
            &[lam],
            live,
            |_| None,
            |sums, f, _| {
                sums.pool_in(&row, &[1.0 / f[0]], true);
            },
        );
        matches!(went, Late::Live { .. })
    }

    /// Whether this window's sums and counts are `n_slots` wide: a file
    /// written for another spec's slots is not restored into this one. Every
    /// sum it holds, not the oldest alone (review P7).
    pub fn fits(&self, n_slots: usize) -> bool {
        let wide = |s: &Spread| {
            [s.w.len(), s.var.len(), s.n.len()] == [n_slots; 3]
                && (s.lost.is_empty() || s.lost.len() == n_slots)
        };
        (self.rows.is_empty() || self.rows.len() == n_slots)
            && self.snaps.prefixes().all(|s| wide(&s))
            && self.snaps.iter().all(|(s, _)| wide(&s))
            && (self.snaps.is_of_prefixes() || self.snaps.is_whole())
    }

    /// The window of a file saved before it kept its rows' own sums made one
    /// that does: each entry of its ring held every residual before one of
    /// its rows, beside the stream's spread `(w, var)` of all of them, and
    /// becomes the sums from that row on, by the subtraction the file was
    /// read by, so the first read after the load is the one it would have
    /// made. The stream's own spread then holds no row. Nothing to do for a
    /// file saved since.
    pub fn convert(&mut self, decay: Decay, (w, var): (&mut [f64], &mut [f64])) {
        if !self.snaps.is_of_prefixes() {
            return;
        }
        let (clock, rows) = (self.clock, std::mem::take(&mut self.rows));
        self.snaps.convert(1, |at, f, old| {
            let f = f.map_or_else(|| decay.factor(clock - at.clock), |f| f[0]);
            let mut out = old.emptied();
            let mut lost = vec![0; w.len()];
            for s in 0..w.len() {
                let n = rows.get(s).map_or(0, |now| now.saturating_sub(old.n[s]));
                let then = (old.w[s], old.var[s]);
                if n > 0
                    && let Some((wr, v)) = truncated_scalar(w[s], var[s], then.0, then.1, f)
                {
                    (out.w[s], out.var[s], out.n[s]) = (wr, v.max(0.0), n);
                    lost[s] = u64::from(!truncated_scalar_resolved((w[s], var[s]), then, f, n));
                }
            }
            if lost.contains(&1) {
                out.lost = lost;
            }
            out
        });
        self.rows = vec![0; w.len()];
        w.fill(0.0);
        var.fill(0.0);
    }

    /// The budget is configuration, which a state does not carry; one that
    /// thins the window as it is set may close the block the stream's own
    /// spread holds.
    pub fn set_budget(&mut self, budget: Option<WindowBudget>, spread: (&mut [f64], &mut [f64])) {
        let none = RowOf {
            resid: &[],
            weight: 0.0,
        };
        let (snaps, _, mut live) = self.beside(spread, none, 1.0);
        snaps.set_budget(budget, &mut live);
    }

    /// The window's shadow (docs/PLAN.md task 115 (d)): each block a spread
    /// of `n_slots` slots, as `learn` begins one.
    pub fn shadow(&self, n_slots: usize) -> WindowShadow {
        self.snaps
            .shadow(self.clock, Self::spread_bytes(n_slots))
            .unsettled()
    }

    /// The bytes of a [`Spread`] of `n_slots`: a weight, a mean square and a
    /// count each.
    fn spread_bytes(n_slots: usize) -> usize {
        n_slots * (2 * std::mem::size_of::<f64>() + std::mem::size_of::<u64>())
    }

    /// [`WindowShadow::could_refuse`] of [`Self::shadow`], without forming
    /// it.
    pub fn could_refuse(&self, n_slots: usize, rows: usize) -> bool {
        self.snaps.could_refuse(rows, Self::spread_bytes(n_slots))
    }

    /// A refusing budget's overrun: the window's bytes and its cadence.
    pub fn over_budget(&self) -> Option<(usize, Cadence)> {
        self.snaps.over_budget()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spread's snapshot counts every vector it holds in its footprint,
    /// and holds nothing else: a field added to it and not to the footprint
    /// fails here, as one did in two of the models' snapshots
    /// (docs/PLAN.md task 130).
    #[test]
    fn the_footprint_counts_every_vector() {
        let snap = Spread {
            w: vec![1.0; 3],
            var: vec![2.0; 5],
            n: vec![4; 2],
            lost: vec![1; 4],
        };
        let state = serde_json::to_value(&snap).unwrap();
        let values = state.as_object().unwrap().values();
        let numbers: usize = values.map(|v| v.as_array().map_or(1, Vec::len)).sum();
        assert_eq!(snap.footprint(), numbers * std::mem::size_of::<f64>());
    }

    /// A row whose block is short in the field named.
    struct Short(usize);

    impl Live<Spread> for Short {
        fn row(&self) -> impl Offer<Spread> + '_ {
            let mut s = Spread {
                w: vec![1.0; 2],
                var: vec![1.0; 2],
                n: vec![1; 2],
                lost: Vec::new(),
            };
            match self.0 {
                0 => s.w.clear(),
                1 => drop(s.var.pop()),
                2 => s.n.push(0),
                _ => s.lost.push(1),
            }
            s
        }

        fn sums(&self) -> Spread {
            unreachable!("a block a row closes none")
        }

        fn clear(&mut self) {}
    }

    /// One slot's step of the stream's own spread.
    fn fold((w, var): (&mut [f64], &mut [f64]), lam: f64, (r, weight): (f64, f64), folds: bool) {
        let w_new = lam * w[0] + weight;
        if r.is_finite() && folds && w_new > 0.0 {
            var[0] = (lam * w[0] * var[0] + weight * r * r) / w_new;
            w[0] = w_new;
        } else {
            w[0] *= lam;
        }
    }

    /// Review P7: a ring is held to its width at every snapshot, not the
    /// boundary alone. A damaged file whose later snapshot was short passed
    /// `fits` and panicked once the window moved onto it.
    #[test]
    fn a_ring_with_a_short_later_snapshot_does_not_fit() {
        let mut ring =
            ResidWindow::new(5.0, Cadence::EVERY_ROW, WindowClosed::Right, None).unwrap();
        let (mut w, mut var) = (vec![1.0, 1.0], vec![0.5, 0.5]);
        for i in 0..4 {
            let d = if i == 0 { 0.0 } else { 1.0 };
            ring.learn(d, None, 0.9, (&mut w, &mut var), (&[0.1, 0.2], 1.0));
        }
        assert!(
            ring.snaps.iter().count() >= 2,
            "the fixture: snapshots past the boundary"
        );
        assert!(ring.fits(2));
        for which in 0..4 {
            let mut damaged = ring.clone();
            let row = Stamp::from(7.0);
            damaged.snaps.stamp_next(row);
            let short = Short(which);
            damaged.snaps.learn(&mut 7.0, 0.0, &[1.0], &mut { short });
            assert!(!damaged.fits(2), "a later sum's field {which} damaged");
        }
    }

    /// **A window that holds none of a slot's residuals reads none**
    /// (docs/PLAN.md task 217), by the count of them. Sixty residuals at a
    /// weight of `1e-300`, then 300 rows with none at `lam = 0.75`: a weight
    /// over every row ages into the subnormal range and sticks a few steps
    /// above 0, which a window of 5 once read as a spread (a `sigma` of 0,
    /// where a slot never seen reads none). A
    /// residual at weight 0 is no row of the window; one at `1e-310` is.
    #[test]
    fn a_window_holding_none_of_a_slots_residuals_reads_none() {
        let lam = 0.75;
        for last in [None, Some(0.0), Some(1e-310)] {
            let mut ring =
                ResidWindow::new(5.0, Cadence::EVERY_ROW, WindowClosed::Right, None).unwrap();
            let (mut w, mut var) = (vec![0.0], vec![0.0]);
            let (mut all, mut stuck) = (0.0, f64::NAN);
            for i in 0..361 {
                if i == 360 {
                    stuck = all;
                }
                let (r, weight) = match i {
                    0..60 => (f64::from(i % 5) - 2.0, 1e-300),
                    360 => last.map_or((f64::NAN, 1.0), |wt| (1.5, wt)),
                    _ => (f64::NAN, 1.0),
                };
                let d = if i == 0 { 0.0 } else { 1.0 };
                let step = if i == 0 { 1.0 } else { lam };
                let folds = ring.learn(d, None, step, (&mut w, &mut var), (&[r], weight));
                fold((&mut w, &mut var), step, (r, weight), folds);
                all = step * all + if r.is_finite() { weight } else { 0.0 };
            }
            assert!(
                stuck > 0.0 && stuck < 1e-320,
                "the fixture: a stuck weight, {stuck:e}"
            );
            let got = ring.inside(0, w[0], var[0]);
            match last {
                Some(wt) if wt > 0.0 => assert!(
                    got.is_some_and(|v| (v - 2.25).abs() < 1e-6),
                    "a residual of weight {wt:e} inside: {got:?}"
                ),
                _ => assert_eq!(got, None, "the last row's residual {last:?}"),
            }
        }
    }

    /// Fable 2026-12-10, Q3: rows learned out of their own order, as under
    /// `label_clock`, each keyed by its own time, read the spread of the
    /// residuals learned and younger than the window, by their own times,
    /// summed directly. A row learned after a younger one is late
    /// ([`rheon_core::Stacks::next_is_late`]): no step, its weight
    /// discounted by how much older it is, as the stream hands it; one
    /// learned once it is a window old is in no reading.
    #[test]
    fn rows_learned_out_of_order_are_held_by_their_own_time() {
        let (h, window) = (7.0, 10.0);
        let decay = Decay::Halflife(h);
        let mut ring =
            ResidWindow::new(window, Cadence::EVERY_ROW, WindowClosed::Right, None).unwrap();
        let (mut w, mut var) = (vec![0.0], vec![0.0]);
        let mut learned: Vec<(f64, f64)> = Vec::new();
        let mut newest: Option<f64> = None;
        let mut late_rows = 0;
        // Each row at `t = i`, learned in the order of its label time
        // `t + delay`, the delays unequal so rows overtake one another.
        let mut order: Vec<(f64, f64, f64)> = (0..80u32)
            .map(|i| {
                let t = f64::from(i);
                let delay = [1.0, 6.0, 2.0, 13.0, 3.0][i as usize % 5];
                (
                    t + delay,
                    t,
                    f64::from(i % 7) - 3.0 + if i == 40 { 25.0 } else { 0.0 },
                )
            })
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        for (_, t, r) in order {
            let (d, age) = match newest {
                Some(n) if t >= n => (t - n, 0.0),
                Some(n) => (0.0, n - t),
                None => (0.0, 0.0),
            };
            let now = newest.map_or(t, |n| n.max(t));
            late_rows += usize::from(age > 0.0);
            let (lam, weight) = (decay.factor(d), decay.factor(age));
            let spread = (&mut w[..], &mut var[..]);
            let folds = ring.learn(d, Some(Stamp::from(t)), lam, spread, (&[r], weight));
            fold((&mut w, &mut var), lam, (r, weight), folds);
            newest = Some(now);
            learned.push((t, r));
            let (mut num, mut den) = (0.0, 0.0);
            for &(ti, ri) in learned.iter().filter(|(ti, _)| now - ti < window) {
                let a = decay.factor(now - ti);
                num += a * ri * ri;
                den += a;
            }
            let got = ring.inside(0, w[0], var[0]);
            if den == 0.0 {
                assert_eq!(got, None, "nothing inside at {now}");
                continue;
            }
            let want = num / den;
            let got = got.unwrap_or_else(|| panic!("a spread at {now}"));
            assert!(
                (got - want).abs() <= 1e-13 * want,
                "at {now}, row {t}: {got} vs {want}"
            );
        }
        assert!(
            late_rows > 20,
            "the fixture: rows learned late, {late_rows}"
        );
    }

    /// The ring's reading is the spread of the residuals inside the window,
    /// summed directly: the rows whose age at the last learned row is less
    /// than the window (at most it, under `closed = "both"`), each at
    /// `0.5^(age/h)`, across an irregular clock -- whose steps of 1 and 2
    /// put rows exactly one window back -- and a burst the window drops.
    #[test]
    fn the_spread_inside_is_the_direct_sum_over_the_window() {
        for closed in [WindowClosed::Right, WindowClosed::Both] {
            spread_inside_is_the_direct_sum(closed);
        }
    }

    fn spread_inside_is_the_direct_sum(closed: WindowClosed) {
        let (h, window) = (7.0, 10.0);
        let decay = Decay::Halflife(h);
        let inside = |age: f64| match closed {
            WindowClosed::Right => age < window,
            WindowClosed::Both => age <= window,
        };
        let mut on_the_edge = 0;
        let mut ring = ResidWindow::new(window, Cadence::EVERY_ROW, closed, None).unwrap();
        let (mut w, mut var) = (vec![0.0], vec![0.0]);
        let mut rows: Vec<(f64, f64)> = Vec::new();
        let mut clock = 0.0;
        for i in 0..60u32 {
            let d = if i % 4 == 3 { 2.0 } else { 1.0 };
            let r = if (20..25).contains(&i) {
                30.0
            } else {
                f64::from(i % 5) - 2.0
            };
            if let Some(&(last, _)) = rows.last() {
                let (mut num, mut den) = (0.0, 0.0);
                on_the_edge += rows.iter().filter(|(t, _)| last - t == window).count();
                for &(t, r) in rows.iter().filter(|(t, _)| inside(last - t)) {
                    let a = decay.factor(last - t);
                    num += a * r * r;
                    den += a;
                }
                let got = ring.inside(0, w[0], var[0]).unwrap();
                let want = num / den;
                assert!(
                    (got - want).abs() <= 1e-13 * want,
                    "{closed:?}, row {i}: {got} vs {want}"
                );
            }
            let lam = decay.factor(d);
            let folds = ring.learn(d, None, lam, (&mut w, &mut var), (&[r], 1.0));
            clock += d;
            fold((&mut w, &mut var), lam, (r, 1.0), folds);
            rows.push((clock, r));
        }
        assert!(
            on_the_edge > 5,
            "rows must sit exactly one window back for the edge to be tested"
        );
    }
}

#[cfg(test)]
#[path = "resid_window_tests.rs"]
mod ring_tests;
