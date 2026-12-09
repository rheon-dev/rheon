//! The fit kept as its blocks, repaired where a row changes it.
//!
//! The isotonic fit of points in increasing `x` is constant on blocks of
//! adjacent points, each block's value its weighted mean `S / W`, the
//! values strictly increasing from block to block (strictly decreasing for
//! a non-increasing fit). Pool-adjacent-violators forms each block by
//! merging adjacent blocks whose values are out of order, and a merge
//! reads only the merged blocks' own points: it holds whatever lies
//! outside them. So when one point changes (a row added to it, a row
//! taken from it, a new point, a point gone), every block but the one
//! holding it is still a block of the new fit, and the new fit is
//! pool-adjacent-violators run again over that block's points alone,
//! its pieces then merged outward with the blocks beside them while they
//! are out of order ([`Blocks::repair`]). A row costs the points of the
//! blocks it touches and a binary search, where a refit in full costs
//! every point.
//!
//! A point is a run of rows of equal `x`, pooled as scikit-learn's
//! `_make_unique` pools them, `W = 0 + w_1 + w_2 ...` and
//! `S = 0 + y_1 w_1 + y_2 w_2 ...` in the rows' order (under a window each
//! row is held); without a window each row is already a point, its `W` and
//! `S` kept.
//! A block's `W` and `S` are its points' summed left to right with
//! Neumaier's compensation, formed again from its points whenever it is
//! formed, so that a block's value depends on which points it holds and not
//! on the merges that made it. While pool-adjacent-violators runs, a piece
//! carries compensated sums of its own, within a rounding or two of its
//! points' exact sums; two pieces whose values come that close are ordered
//! on the exact sums ([`super::exact`]). Every merge is then the exact
//! fit's, whose blocks are unique, so a fit formed in full on a restore is
//! the fit the rows were repaired to, to the bit.

use super::OutOfBounds;
use super::exact;
use super::fit::line;

/// Two values this close, relative to the larger, are compared exactly: a
/// piece's compensated running sums are within a rounding or two of the
/// exact sums of its points, so two values further apart than this are in
/// the exact means' order.
const TIE: f64 = 16.0 * f64::EPSILON;

/// A sum with Neumaier's compensation (Neumaier 1974): the rounding of
/// each addition kept beside the sum, added back when it is read.
#[derive(Debug, Clone, Copy)]
struct Sum {
    sum: f64,
    lost: f64,
}

impl Sum {
    fn of(v: f64) -> Self {
        Self { sum: v, lost: 0.0 }
    }

    fn add(&mut self, v: f64) {
        let t = self.sum + v;
        self.lost += if self.sum.abs() >= v.abs() {
            (self.sum - t) + v
        } else {
            (v - t) + self.sum
        };
        self.sum = t;
    }

    fn join(&mut self, o: Sum) {
        self.add(o.sum);
        self.lost += o.lost;
    }

    /// The sum: a single term's own bits, as it was given.
    fn total(&self) -> f64 {
        self.sum + self.lost
    }
}

/// A block under construction: its first row, its weight and its sum.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Piece {
    start: usize,
    w: Sum,
    s: Sum,
}

impl Piece {
    fn value(&self) -> f64 {
        self.s.total() / self.w.total()
    }
}

/// The rows a fit is formed from, sorted by `x`: each row's kept weight,
/// and its `y` (a window's rows) or its point's sum `S` (no window, where
/// a row is a point).
pub(crate) struct Rows<'a> {
    pub x: &'a [f64],
    pub w: &'a [f64],
    pub v: &'a [f64],
    pub windowed: bool,
}

impl Rows<'_> {
    /// The point whose rows start at row `i`: the row after its last, its
    /// weight and its sum.
    fn point(&self, i: usize) -> (usize, f64, f64) {
        if !self.windowed {
            return (i + 1, self.w[i], self.v[i]);
        }
        let x = self.x[i];
        let mut w = 0.0 + self.w[i];
        let mut s = 0.0 + self.v[i] * self.w[i];
        let mut j = i + 1;
        while j < self.x.len() && self.x[j] == x {
            w += self.w[j];
            s += self.v[j] * self.w[j];
            j += 1;
        }
        (j, w, s)
    }

    /// The rows `[lo, hi)` of the point holding row `i`.
    fn point_of(&self, i: usize) -> (usize, usize) {
        if !self.windowed {
            return (i, i + 1);
        }
        let x = self.x[i];
        (
            self.x.partition_point(|&v| v < x),
            self.x.partition_point(|&v| v <= x),
        )
    }

    /// The weight and the sum of the points of rows `[lo, hi)`, summed
    /// left to right from the first point's with Neumaier's compensation:
    /// within about a rounding of the exact sums at any length, where a
    /// plain sum's error grows with the points it adds (and scipy's, which
    /// forms a merged block's sum again as its mean times its weight, with
    /// the merges it went through).
    fn sums(&self, lo: usize, hi: usize) -> (f64, f64) {
        let (mut i, w0, s0) = self.point(lo);
        let (mut w, mut s) = (Sum::of(w0), Sum::of(s0));
        while i < hi {
            let (j, pw, ps) = self.point(i);
            w.add(pw);
            s.add(ps);
            i = j;
        }
        (w.total(), s.total())
    }

    /// The points of rows `[lo, hi)`: their weights and their sums.
    fn points(&self, lo: usize, hi: usize) -> impl Iterator<Item = (f64, f64)> + '_ {
        let mut i = lo;
        std::iter::from_fn(move || {
            (i < hi).then(|| {
                let (j, w, s) = self.point(i);
                i = j;
                (w, s)
            })
        })
    }

    /// Whether the points of rows `l` beside those of rows `r`, valued `lv`
    /// and `rv` by running sums, are out of order: decided on their points'
    /// exact sums where the two values are within [`TIE`], so that every
    /// decision is the exact one and the blocks are the exact fit's, however
    /// the pieces were formed.
    fn out_of_order(
        &self,
        lv: f64,
        rv: f64,
        l: (usize, usize),
        r: (usize, usize),
        increasing: bool,
    ) -> bool {
        if (lv - rv).abs() <= TIE * lv.abs().max(rv.abs()) {
            let wl = exact::sum(self.points(l.0, l.1).map(|p| p.0));
            let sl = exact::sum(self.points(l.0, l.1).map(|p| p.1));
            let wr = exact::sum(self.points(r.0, r.1).map(|p| p.0));
            let sr = exact::sum(self.points(r.0, r.1).map(|p| p.1));
            let o = exact::order(&sl, &wl, &sr, &wr);
            return if increasing { o >= 0 } else { o <= 0 };
        }
        violates(lv, rv, increasing)
    }
}

/// Whether a block of value `l` beside a block of value `r` to its right
/// are out of order: pool-adjacent-violators merges them. Equal values
/// merge too, as scipy's `>=` merges them, so the blocks' values are
/// strictly monotone.
fn violates(l: f64, r: f64, increasing: bool) -> bool {
    if increasing { l >= r } else { l <= r }
}

/// The fit as its blocks, in increasing `x`: each block's first row, its
/// weight `W` and its sum `S`. Never state: formed from the rows.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Blocks {
    start: Vec<usize>,
    w: Vec<f64>,
    s: Vec<f64>,
}

impl Blocks {
    pub(crate) fn clear(&mut self) {
        self.start.clear();
        self.w.clear();
        self.s.clear();
    }

    /// The block holding row `i`.
    fn of(&self, i: usize) -> usize {
        self.start.partition_point(|&s| s <= i) - 1
    }

    /// The first row of block `k`, or `n` past the last.
    fn first(&self, k: usize, n: usize) -> usize {
        self.start.get(k).copied().unwrap_or(n)
    }

    /// Block `k`'s value, `S / W`, clipped to `[lo, hi]`.
    fn value(&self, k: usize, lo: f64, hi: f64) -> f64 {
        (self.s[k] / self.w[k]).max(lo).min(hi)
    }

    /// The fit formed in full.
    pub(crate) fn rebuild(&mut self, rows: &Rows, increasing: bool, stack: &mut Vec<Piece>) {
        self.clear();
        self.repair(rows, increasing, 0, 0, stack);
    }

    /// Row `i` was inserted into the rows.
    pub(crate) fn inserted(
        &mut self,
        rows: &Rows,
        increasing: bool,
        i: usize,
        stack: &mut Vec<Piece>,
    ) {
        if self.start.is_empty() {
            return self.rebuild(rows, increasing, stack);
        }
        // The row joins the block it lands in; a block that began at `i`
        // now begins at the row, the blocks after it move on by one.
        let k = self.of(i);
        for s in &mut self.start[k + 1..] {
            *s += 1;
        }
        // Where a block began inside the row's point, the blocks either
        // side of it are formed again together.
        let (lo, hi) = rows.point_of(i);
        let (a, b) = (self.of(lo).min(k), self.of(hi - 1).max(k) + 1);
        self.repair(rows, increasing, a, b, stack);
    }

    /// Row `i` was taken out of the rows.
    pub(crate) fn removed(
        &mut self,
        rows: &Rows,
        increasing: bool,
        i: usize,
        stack: &mut Vec<Piece>,
    ) {
        let k = self.of(i);
        for s in &mut self.start[k + 1..] {
            *s -= 1;
        }
        if self.start[k] == self.first(k + 1, rows.x.len()) {
            // The block was the row's point alone: its neighbours were in
            // order across it, so they are in order beside each other.
            self.start.remove(k);
            self.w.remove(k);
            self.s.remove(k);
            return;
        }
        self.repair(rows, increasing, k, k + 1, stack);
    }

    /// Row `i`'s weight or sum changed.
    pub(crate) fn changed(
        &mut self,
        rows: &Rows,
        increasing: bool,
        i: usize,
        stack: &mut Vec<Piece>,
    ) {
        let k = self.of(i);
        self.repair(rows, increasing, k, k + 1, stack);
    }

    /// Blocks `[ba, bb)` formed again: pool-adjacent-violators over their
    /// points, each piece merged with the blocks to its left while they
    /// are out of order, the last merged with the blocks to its right while
    /// they are; then each block formed's sums taken from its points.
    fn repair(
        &mut self,
        rows: &Rows,
        increasing: bool,
        ba: usize,
        bb: usize,
        stack: &mut Vec<Piece>,
    ) {
        let n = rows.x.len();
        let nb = self.start.len();
        // With no blocks yet, every row is to be formed.
        let (a, e) = if nb == 0 {
            (0, n)
        } else {
            (self.first(ba, n), self.first(bb, n))
        };
        stack.clear();
        let mut lb = ba;
        let mut i = a;
        while i < e {
            let (j, w, s) = rows.point(i);
            stack.push(Piece {
                start: i,
                w: Sum::of(w),
                s: Sum::of(s),
            });
            self.settle(rows, stack, &mut lb, j, increasing);
            i = j;
        }
        let mut rb = bb;
        while rb < nb {
            let Some(&top) = stack.last() else { break };
            let (r0, r1) = (self.start[rb], self.first(rb + 1, n));
            let rv = self.s[rb] / self.w[rb];
            if !rows.out_of_order(top.value(), rv, (top.start, r0), (r0, r1), increasing) {
                break;
            }
            let top = stack.last_mut().expect("a piece");
            top.w.join(Sum::of(self.w[rb]));
            top.s.join(Sum::of(self.s[rb]));
            rb += 1;
            self.settle(rows, stack, &mut lb, r1, increasing);
        }
        let end = self.first(rb, n);
        for q in 0..stack.len() {
            let hi = stack.get(q + 1).map_or(end, |p| p.start);
            let (w, s) = rows.sums(stack[q].start, hi);
            stack[q].w = Sum::of(w);
            stack[q].s = Sum::of(s);
        }
        self.start.splice(lb..rb, stack.iter().map(|p| p.start));
        self.w.splice(lb..rb, stack.iter().map(|p| p.w.sum));
        self.s.splice(lb..rb, stack.iter().map(|p| p.s.sum));
        // Scratch holds nothing between rows: a model and its restore are
        // alike to the last field.
        stack.clear();
    }

    /// Merge the top of `stack`, whose rows end before `end`, with what
    /// lies to its left (the piece below it, or the kept block `lb - 1`
    /// when it is the only piece) while they are out of order.
    fn settle(
        &self,
        rows: &Rows,
        stack: &mut Vec<Piece>,
        lb: &mut usize,
        end: usize,
        increasing: bool,
    ) {
        loop {
            let n = stack.len();
            if n >= 2 {
                let (l, r) = (stack[n - 2], stack[n - 1]);
                let (lr, rr) = ((l.start, r.start), (r.start, end));
                if !rows.out_of_order(l.value(), r.value(), lr, rr, increasing) {
                    return;
                }
                stack[n - 2].w.join(r.w);
                stack[n - 2].s.join(r.s);
                stack.pop();
            } else if n == 1 && *lb > 0 {
                let k = *lb - 1;
                let r = stack[0];
                let (lr, rr) = ((self.start[k], r.start), (r.start, end));
                let lv = self.s[k] / self.w[k];
                if !rows.out_of_order(lv, r.value(), lr, rr, increasing) {
                    return;
                }
                let (mut w, mut s) = (Sum::of(self.w[k]), Sum::of(self.s[k]));
                w.join(r.w);
                s.join(r.s);
                stack[0] = Piece {
                    start: self.start[k],
                    w,
                    s,
                };
                *lb = k;
            } else {
                return;
            }
        }
    }

    /// The fit read at `x` over rows at `xs` (sorted, each of positive
    /// weight), clipped to `[lo, hi]`: [`super::fit::interp`]'s rules over
    /// the distinct `x` and the values of their blocks.
    pub(crate) fn read(&self, xs: &[f64], x: f64, oob: OutOfBounds, lo: f64, hi: f64) -> f64 {
        let n = xs.len();
        if n == 0 {
            return f64::NAN;
        }
        let at = |i: usize| self.value(self.of(i), lo, hi);
        let (first, last) = (xs[0], xs[n - 1]);
        if first == last {
            return at(0);
        }
        let x = match oob {
            OutOfBounds::Nan if x < first || x > last => return f64::NAN,
            OutOfBounds::Nan => x,
            OutOfBounds::Clip => x.max(first).min(last),
        };
        if x == last {
            return at(n - 1);
        }
        // The last row at or below `x`, and the first above it (`x` is
        // below the last): the two distinct `x` either side.
        let j = xs.partition_point(|&v| v <= x) - 1;
        let k = self.of(j);
        let v = self.value(k, lo, hi);
        if xs[j] == x {
            return v;
        }
        // Row `j + 1` is in block `k`, or begins the next.
        let k1 = if self.start.get(k + 1) == Some(&(j + 1)) {
            k + 1
        } else {
            k
        };
        line(x, xs[j], v, xs[j + 1], self.value(k1, lo, hi))
    }

    /// The distinct `x` and the fit there, clipped to `[lo, hi]`.
    pub(crate) fn points(&self, xs: &[f64], lo: f64, hi: f64) -> (Vec<f64>, Vec<f64>) {
        let (mut fx, mut fy) = (Vec::new(), Vec::new());
        for (i, &x) in xs.iter().enumerate() {
            if fx.last() != Some(&x) {
                fx.push(x);
                fy.push(self.value(self.of(i), lo, hi));
            }
        }
        (fx, fy)
    }
}

#[cfg(test)]
#[path = "blocks/tests.rs"]
mod tests;
