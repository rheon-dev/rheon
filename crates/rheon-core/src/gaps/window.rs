//! A regression's accumulators over a window: sums of the window's own rows
//! ([`crate::Stacks`]), pooled as [`crate::ewcov`]'s `pool` module pools
//! moments. Beside each Gram's, target `j` has a weight, a mean and
//! cross-moments of its own; with `W1` and `W2` its weights in two sets of
//! rows, `a = W1/W`, `b = W2/W`, `dy` the difference of its two means and
//! `dz` that of the feature row's over its rows,
//!
//! ```text
//! c = a c1 + b c2 + a b dy dz,   v = a v1 + b v2 + a b dy²
//! ```
//!
//! Both means are pairs, as a Gram's are. The mean over every row, `m`, is
//! one double: no cross-moment is about it, and no output of a model with a
//! window reads it. So is the mean in the target's own moments, a copy of the
//! first part of the cross-moments' pair, which every difference is taken of.
//!
//! **Which Gram a target reads.** Targets part and never join ([`Grams`]),
//! so the later of two sets of rows parts them at least as finely as the
//! earlier, whose Gram for a target is the one all of its readers read. The
//! live sums part before the window takes a row ([`Acc::part`]), so theirs
//! is the finest partition there is.
//!
//! **A history below the normal range of the rows it is pooled with** is
//! forgotten, as a row forgets one ([`decay_into`]).

use super::*;
use crate::ewcov::pool::{
    self, Means, RowOf, copy_or_zero, difference, differences, no_weight, pool_moment_words,
    pooled_mean, pooled_means, pooled_variance,
};
use crate::window::{Aggregate, Offer, Pack, Packer, Unpacker};

impl Pack for TargetGaps {
    fn pack(&self, out: &mut Packer) {
        out.dim(usize::from(*self == Self::Pairwise));
    }

    fn unpack(from: &mut Unpacker<'_>) -> Self {
        if from.dim() == 1 {
            Self::Pairwise
        } else {
            Self::OwnRows
        }
    }

    /// The same: it is the shape.
    fn refill(&mut self, _: &mut Unpacker<'_>) {}
}

/// The bytes a budget counts of the sums of `n` Grams over `k` slots and `t`
/// targets.
pub(crate) fn sums_bytes(n: usize, t: usize, k: usize) -> usize {
    // The all-row weight, count and mean; per target its Gram, weight, count,
    // mean and cross-moments, its feature means, and its own three moments.
    // Its two means are pairs.
    let cross = 2 + k + t * (5 + 3 * k);
    n * pool::entry_bytes(k, false) + (cross + 3 * t) * std::mem::size_of::<f64>()
}

/// How many Grams a partition has.
fn parts_of(of: &[usize]) -> usize {
    of.iter().max().map_or(1, |m| m + 1)
}

/// One learned row as a window's block: the feature row `z` and the targets
/// present on it.
#[derive(Clone, Copy)]
pub(crate) struct AccRow<'a> {
    /// The Gram each target reads in the live sums, which have parted for
    /// the row.
    pub(crate) of: &'a [usize],
    pub(crate) z: &'a [f64],
    pub(crate) y: &'a [Option<f64>],
    pub(crate) w: f64,
    pub(crate) gaps: TargetGaps,
}

impl AccRow<'_> {
    pub(crate) fn bytes(&self) -> usize {
        sums_bytes(parts_of(self.of), self.of.len(), self.z.len())
    }

    fn moments(&self) -> RowOf<'_> {
        RowOf {
            x: self.z,
            w: self.w,
            prior: false,
        }
    }

    /// Target `j`'s weight and value: 0 and 0 where it learns nothing.
    fn target(&self, j: usize) -> (f64, f64) {
        match self.y.get(j).copied().flatten() {
            Some(y) if self.w > 0.0 => (self.w, y),
            _ => (0.0, 0.0),
        }
    }

    /// The words [`Pack`] writes of [`Self::owned`].
    pub(crate) fn write(&self, out: &mut Packer) {
        let t = self.of.len();
        out.dim(1);
        self.moments().write(out);
        out.dim(t);
        self.of.iter().for_each(|o| out.word(*o as u64));
        out.dim(t);
        (0..t).for_each(|j| out.f64(self.target(j).0));
        // `Cross`: `w`, `m`, `mj`, `my`, `c`, the three low parts, `nj`, `n`.
        out.f64(self.w);
        out.dim(0);
        out.dim(0);
        out.dim(t);
        (0..t).for_each(|j| out.f64(self.target(j).1));
        (0..5).for_each(|_| out.dim(0));
        out.word(u64::from(self.w > 0.0));
        // No target moments, and that this is a row alone.
        out.dim(0);
        Some(self.gaps).pack(out);
    }

    pub(crate) fn owned(self) -> AccSnap {
        let of_target = |j: usize| self.target(j);
        let t = self.of.len();
        AccSnap {
            grams: GramsSnap {
                grams: vec![self.moments().into_snapshot()],
                of: self.of.to_vec(),
            },
            wj: (0..t).map(|j| of_target(j).0).collect(),
            cross: Cross {
                w: self.w,
                my: (0..t).map(|j| of_target(j).1).collect(),
                n: u64::from(self.w > 0.0),
                ..Cross::default()
            },
            tm: None,
            row: Some(self.gaps),
        }
    }
}

/// `c = a c1 + b c2 + (ab dy) dz` of one target, `c2` empty for a row alone.
#[inline]
fn pool_cross(out: &mut [f64], c1: &[f64], c2: &[f64], dz: &[f64], (a, b): (f64, f64), dy: f64) {
    let v = a * b * dy;
    if c2.is_empty() {
        for ((o, &c1), &d) in out.iter_mut().zip(c1).zip(dz) {
            *o = a * c1 + v * d;
        }
    } else {
        for (((o, &c1), &c2), &d) in out.iter_mut().zip(c1).zip(c2).zip(dz) {
            *o = (a * c1 + b * c2) + v * d;
        }
    }
}

impl AccSnap {
    /// The bytes a budget counts of these, a row alone.
    pub(super) fn row_bytes(&self) -> usize {
        let k = self.grams.grams.first().map_or(0, |g| g.m.len());
        sums_bytes(parts_of(&self.grams.of), self.grams.of.len(), k)
    }

    /// The live sums decayed by `lam`, as an entry of the window whose rows
    /// they are of.
    pub(crate) fn held(acc: &Acc, lam: f64) -> Self {
        let mut out = Self::none(0, 0);
        out.set_held(acc, lam);
        out
    }

    /// [`Self::held`] written over these, whose room is reused.
    pub(crate) fn set_held(&mut self, acc: &Acc, lam: f64) {
        let Self {
            grams: GramsSnap { grams, of },
            wj,
            cross,
            tm,
            row,
        } = self;
        let from = &acc.grams.grams;
        grams.truncate(from.len());
        for (i, g) in from.iter().enumerate() {
            match grams.get_mut(i) {
                Some(out) => out.set_held(g, lam),
                None => grams.push(Moments::held(g, lam)),
            }
        }
        of.clone_from(&acc.grams.of);
        wj.clear();
        wj.extend(acc.wj.iter().map(|w| w * lam));
        let Cross {
            w,
            m,
            mj,
            my,
            c,
            m_lo,
            my_lo,
            mj_lo,
            nj,
            n,
        } = cross;
        let live = &acc.cross;
        *w = live.w * lam;
        m.clone_from(&live.m);
        mj.clone_from(&live.mj);
        my.clone_from(&live.my);
        c.clone_from(&live.c);
        m_lo.clear();
        my_lo.clone_from(&live.my_lo);
        mj_lo.clone_from(&live.mj_lo);
        nj.clone_from(&live.nj);
        *n = live.n;
        let tm = tm.get_or_insert_with(|| TargetMoments::none(0));
        acc.tm.held_into(lam, tm);
        *row = None;
    }

    /// Sums of no row, `t` targets reading one Gram over `k` slots.
    fn none(t: usize, k: usize) -> Self {
        let mut cross = Cross::new(t, k);
        cross.m_lo = Vec::new();
        Self {
            grams: GramsSnap {
                grams: vec![Moments::none(k)],
                of: vec![0; t],
            },
            wj: vec![0.0; t],
            cross,
            tm: Some(TargetMoments::none(t)),
            row: None,
        }
    }

    /// The slots a row of it has.
    fn k(&self) -> usize {
        self.grams.grams.first().map_or(0, |g| g.m.len())
    }

    /// A row alone written out as the sums it is, for rows to be added to.
    fn fill(&mut self) {
        if self.row.is_some() {
            let row = std::mem::replace(self, self.emptied());
            self.pool_in(&row, &[1.0], true);
        }
    }

    /// Part the targets that `of` parts, a Gram of its own for each group.
    fn part_as(&mut self, of: &[usize]) {
        let GramsSnap { grams, of: own } = &mut self.grams;
        for j in 1..own.len() {
            // The first of `j`'s Gram that `of` has beside it, or a new one.
            let with = (0..j).find(|&i| own[i] == own[j] && of[i] == of[j]);
            if with.is_none() && (0..j).any(|i| own[i] == own[j]) {
                let g = grams[own[j]].clone();
                let (from, id) = (own[j], grams.len());
                for i in j..own.len() {
                    if own[i] == from && of[i] == of[j] {
                        own[i] = id;
                    }
                }
                grams.push(g);
            }
        }
    }

    /// The Gram that target `j` reads: `None` for a row alone that taught it
    /// nothing.
    fn gram_of(&self, j: usize) -> Option<&Moments> {
        match self.row {
            None => self.grams.grams.get(*self.grams.of.get(j)?),
            Some(gaps) => (self.grams.grams.first())
                .filter(|_| gaps == TargetGaps::Pairwise || self.wj.get(j) > Some(&0.0)),
        }
    }

    /// Whether this is an entry of a window over `t` targets and `k` slots,
    /// whose live sums part them as `live` does: a row alone only where `row`
    /// says one may stand.
    pub(crate) fn fits(&self, t: usize, k: usize, live: &[usize], row: bool) -> bool {
        let (g, c) = (&self.grams, &self.cross);
        let non_neg = |v: f64| v.is_finite() && v >= 0.0;
        let parted = || {
            // Targets that one live Gram serves read one here.
            (0..t).all(|j| {
                let first = live.iter().position(|&o| o == live[j]);
                first.is_some_and(|i| g.of[i] == g.of[j])
            })
        };
        let lone = self.row.is_some();
        g.of.len() == t
            && live.len() == t
            && g.grams.iter().all(|m| m.fits(k, lone, false))
            && parted()
            && self.wj.len() == t
            && self.wj.iter().copied().all(non_neg)
            && non_neg(c.w)
            && c.my.len() == t
            && if lone {
                row && g.grams.len() == 1
                    && self.tm.is_none()
                    && c.m.is_empty()
                    && c.mj.is_empty()
                    && c.c.is_empty()
                    && c.nj.is_empty()
                    && c.my_lo.is_empty()
                    && c.mj_lo.is_empty()
            } else {
                g.of.iter().all(|&o| o < g.grams.len())
                    && c.has_shape(t, k, Lows::Targets)
                    && self.tm.as_ref().is_none_or(|tm| tm.fits(t))
            }
    }

    /// Target `j`'s weight.
    #[inline]
    pub(crate) fn weight(&self, j: usize) -> f64 {
        self.wj[j]
    }

    /// The weight over every row.
    #[inline]
    pub(crate) fn weight_of_all(&self) -> f64 {
        self.cross.w
    }

    /// Target `j`'s sum of squared weights and count of rows, `None` where
    /// the target moments were not kept.
    fn target_counts(&self, j: usize) -> Option<(f64, u64)> {
        Some((self.tm.as_ref()?.q()[j], self.cross.nj[j]))
    }

    /// Whether target `j`'s variance is lost: a state saved before the
    /// window's sums were its own could not read it.
    fn lost(&self, j: usize) -> bool {
        (self.tm.as_ref()).is_some_and(|tm| self.wj[j] > 0.0 && tm.vars()[j].is_nan())
    }
}

impl Aggregate for AccSnap {
    fn pool_in(&mut self, other: &Self, f: &[f64], older: bool) {
        self.fill();
        let f = f.first().copied().unwrap_or(1.0);
        let (t, k) = (self.wj.len(), self.k());
        if other.wj.len() != t || other.k() != k {
            return;
        }
        self.part_as(&other.grams.of);
        let GramsSnap { grams, of } = &mut self.grams;
        for (g, own) in grams.iter_mut().enumerate() {
            let reader = of.iter().position(|&o| o == g);
            if let Some(theirs) = reader.and_then(|j| other.gram_of(j)) {
                own.pool_in(theirs, &[decay_into(f, theirs.w, own.w)], older);
            }
        }
        // A row alone keeps its features once.
        let row = other.row.is_some();
        let z = if row {
            other.grams.grams[0].m.as_slice()
        } else {
            &[]
        };
        for j in 0..t {
            let f = decay_into(f, other.wj[j], self.wj[j]);
            let (w1, w2) = (self.wj[j], f * other.wj[j]);
            if no_weight(w2) {
                continue;
            }
            let c = &mut self.cross;
            let (m2, c2) = if row {
                (Means { hi: z, lo: &[] }, &[][..])
            } else {
                let (hi, lo) = (&other.cross.mj[j], &other.cross.mj_lo[j]);
                (Means { hi, lo }, other.cross.c[j].as_slice())
            };
            let y2 = (
                other.cross.my[j],
                other.cross.my_lo.get(j).copied().unwrap_or(0.0),
            );
            let rows = if row { 1 } else { other.cross.nj[j] };
            c.nj[j] += rows;
            let w = w1 + w2;
            self.wj[j] = w;
            let (a, b) = (w1 / w, w2 / w);
            let y1 = (c.my[j], c.my_lo[j]);
            let dy = difference(y1, y2);
            let target = if row {
                Some((0.0, other.wj[j] * other.wj[j]))
            } else {
                other.tm.as_ref().map(|tm| (tm.vars()[j], tm.q()[j]))
            };
            match (self.tm.as_mut(), target) {
                (Some(tm), Some((v2, q2))) => {
                    let shares = (w1 > 0.0).then_some((a, b, dy));
                    tm.pool(j, (y2.0, v2, f * f * q2), shares);
                }
                _ => self.tm = None,
            }
            if no_weight(w1) {
                c.mj[j].copy_from_slice(m2.hi);
                copy_or_zero(&mut c.mj_lo[j], m2.lo);
                (c.my[j], c.my_lo[j]) = y2;
                if let Some(tm) = self.tm.as_mut() {
                    tm.set_mean(j, y2.0);
                }
                if row {
                    c.c[j].fill(0.0);
                } else {
                    c.c[j].copy_from_slice(c2);
                }
                continue;
            }
            let (own_m, own_lo, own_c) = (&mut c.mj[j], &mut c.mj_lo[j], &mut c.c[j]);
            for (i, c) in own_c.iter_mut().enumerate() {
                let (m1, m2) = ((own_m[i], own_lo[i]), m2.get(i));
                let dz = difference(m1, m2);
                let was = match c2.get(i) {
                    Some(c2) => a * *c + b * c2,
                    None => a * *c,
                };
                *c = was + (a * b * dy) * dz;
                (own_m[i], own_lo[i]) = pooled_mean(m1, m2, dz, a, b);
            }
            (c.my[j], c.my_lo[j]) = pooled_mean(y1, y2, dy, a, b);
            if let Some(tm) = self.tm.as_mut() {
                tm.set_mean(j, c.my[j]);
            }
        }
        let (w1, w2) = (self.cross.w, f * other.cross.w);
        if no_weight(w2) {
            return;
        }
        let c = &mut self.cross;
        c.w = w1 + w2;
        c.n += other.cross.n;
        let m2 = if row { z } else { other.cross.m.as_slice() };
        if no_weight(w1) {
            c.m.copy_from_slice(m2);
        } else {
            let (a, b) = (w1 / c.w, w2 / c.w);
            for (m, &m2) in c.m.iter_mut().zip(m2) {
                *m = pooled_mean((*m, 0.0), (m2, 0.0), m2 - *m, a, b).0;
            }
        }
    }

    /// One Gram for every target, which the first rows part.
    fn emptied(&self) -> Self {
        let mut none = Self::none(self.wj.len(), self.k());
        if self.row.is_none() && self.tm.is_none() {
            none.tm = None;
        }
        none
    }

    fn pool_words(
        out: &mut [f64],
        (newer, of): (&[f64], &[usize]),
        (block, its): (&[f64], &[usize]),
        f: &[f64],
    ) -> bool {
        let f = f.first().copied().unwrap_or(1.0);
        pool_acc_words(out, (newer, of), (block, its), f).is_some_and(|(used, its_used)| {
            used == (newer.len(), of.len()) && its_used == (block.len(), its.len())
        })
    }
}

/// The numbers and dimensions a set of sums was written in.
type Used = (usize, usize);

/// Where the numbers of written sums stand, `n` Grams, `t` targets and `k`
/// slots.
#[derive(Clone, Copy, PartialEq)]
struct At {
    n: usize,
    t: usize,
    k: usize,
}

/// `dims` with `want` taken off its head; `None` where that is not there.
#[inline]
fn take<'a>(dims: &'a [usize], want: &[usize]) -> Option<&'a [usize]> {
    dims.strip_prefix(want)
}

fn take_n(dims: &[usize], want: usize, n: usize) -> Option<&[usize]> {
    let (head, rest) = dims.split_at_checked(n)?;
    head.iter().all(|&d| d == want).then_some(rest)
}

impl At {
    /// The numbers a Gram takes: `w`, `m`, its low parts, the triangle, the
    /// rows and the squares.
    #[inline]
    fn gram(self) -> usize {
        3 + 2 * self.k + crate::ewcov::row_at(self.k)
    }

    /// Where the numbers of what follows the Grams begin: which Gram each
    /// target reads; and from there, each target's weight, the all-row
    /// weight, its mean, the targets' feature means, their means, their
    /// cross-moments, the low parts of their means and of their feature
    /// means, their counts, the all-row count and the target moments.
    #[inline]
    fn fields(self) -> [usize; 12] {
        let Self { n, t, k } = self;
        let of = n * self.gram();
        let wj = of + t;
        let w = wj + t;
        let m = w + 1;
        let mj = m + k;
        let my = mj + t * k;
        let c = my + t;
        let my_lo = c + t * k;
        let mj_lo = my_lo + t;
        let nj = mj_lo + t * k;
        let n = nj + t;
        [of, wj, w, m, mj, my, c, my_lo, mj_lo, nj, n, n + 1]
    }

    /// The shape of the sums `dims` begins with, and what is left of them.
    fn of(dims: &[usize]) -> Option<(Self, &[usize])> {
        let (&n, mut dims) = dims.split_first()?;
        let &k = dims.first()?;
        for _ in 0..n {
            dims = take(dims, &[k, k, 0, k, 1, 1, 0, 0])?;
        }
        let &t = dims.first()?;
        dims = take(dims, &[t, t, k, t])?;
        dims = take_n(dims, k, t)?;
        dims = take(dims, &[t, t])?;
        dims = take_n(dims, k, t)?;
        dims = take(dims, &[0, t, t])?;
        dims = take_n(dims, k, t)?;
        dims = take(dims, &[t, 1, t, t, t, 0, 0, 0])?;
        (n > 0 && k > 0 && t > 0).then_some((Self { n, t, k }, dims))
    }

    /// Whether `dims` begins with a row alone's of `t` targets over `k`
    /// slots: whether it is `pairwise`, and what is left of them.
    fn row(self, dims: &[usize]) -> Option<(bool, &[usize])> {
        let Self { t, k, .. } = self;
        let dims = take(dims, &[1, k, 0, 0, 0, 1, 1, 0, 0, t, t, 0, 0, t])?;
        let dims = take(dims, &[0, 0, 0, 0, 0, 0, 1])?;
        let (&gaps, dims) = dims.split_first()?;
        Some((gaps == 1, dims))
    }
}

/// [`Aggregate::pool_words`] of the words of two [`AccSnap`]s at the heads of
/// what they are given, for a model whose entry begins with one: how much of
/// each was read. `None`, `out` then to be passed over, where the shapes are
/// not ones it takes.
pub(crate) fn pool_acc_words(
    out: &mut [f64],
    (newer, of): (&[f64], &[usize]),
    (block, its): (&[f64], &[usize]),
    f: f64,
) -> Option<(Used, Used)> {
    let (at, rest) = At::of(of)?;
    let At { n, t, k } = at;
    let [
        o_of,
        o_wj,
        o_w,
        o_m,
        o_mj,
        o_my,
        o_c,
        o_yl,
        o_ml,
        o_nj,
        o_n,
        o_tm,
    ] = at.fields();
    let words = o_tm + 3 * t;
    let used = (words, of.len() - rest.len());
    // The block's: a row alone's, or sums of a partition no finer.
    let row = at.row(its);
    let (b_at, b_rest) = match row {
        Some((_, rest)) => (At { n: 1, ..at }, rest),
        None => At::of(its)?,
    };
    if (b_at.t, b_at.k) != (t, k) {
        return None;
    }
    let is_row = row.is_some();
    let b_gram = if is_row { 3 + k } else { at.gram() };
    let b_of = b_at.n * b_gram;
    let (b_wj, b_w) = (b_of + t, b_of + 2 * t);
    let [b_m, b_mj, b_my, b_c, b_yl, b_ml, b_nj, b_n, b_tm] = if is_row {
        // Its features are its Gram's mean.
        [1, 1, b_w + 1, 0, 0, 0, 0, b_w + 1 + t, 0]
    } else {
        let [.., m, mj, my, c, yl, ml, nj, n, tm] = b_at.fields();
        [m, mj, my, c, yl, ml, nj, n, tm]
    };
    let b_words = if is_row { b_n + 1 } else { b_tm + 3 * t };
    let (newer, block, out) = (&newer[..words], &block[..b_words], &mut out[..words]);
    let index = |v: f64| v.to_bits() as usize;
    for g in 0..n {
        let j = (0..t).find(|&j| index(newer[o_of + j]) == g)?;
        let theirs = index(block[b_of + j]);
        let same = |i: usize| index(newer[o_of + i]) != g || index(block[b_of + i]) == theirs;
        if !((0..t).all(same) && (is_row || theirs < b_at.n)) {
            return None;
        }
    }
    let pairwise = row.is_some_and(|r| r.0);
    for g in 0..n {
        let j = (0..t).find(|&j| index(newer[o_of + j]) == g)?;
        let held = g * at.gram()..(g + 1) * at.gram();
        let own = &newer[held.clone()];
        if is_row && !pairwise && block[b_wj + j] <= 0.0 {
            out[held].copy_from_slice(own);
            continue;
        }
        let from = if is_row { 0 } else { index(block[b_of + j]) };
        let theirs = &block[from * b_gram..(from + 1) * b_gram];
        let f = decay_into(f, theirs[0], own[0]);
        pool_moment_words(&mut out[held], own, theirs, (k, is_row, false), f);
    }
    out[o_of..o_wj].copy_from_slice(&newer[o_of..o_wj]);
    let count = |a: f64, b: u64| f64::from_bits(a.to_bits() + b);
    let mut pool = |dz: &mut [f64]| {
        for j in 0..t {
            let (mj, cj) = (
                o_mj + j * k..o_mj + (j + 1) * k,
                o_c + j * k..o_c + (j + 1) * k,
            );
            let ml = o_ml + j * k..o_ml + (j + 1) * k;
            let m1 = Means {
                hi: &newer[mj.clone()],
                lo: &newer[ml.clone()],
            };
            let c1 = &newer[cj.clone()];
            let (w1, y1) = (newer[o_wj + j], (newer[o_my + j], newer[o_yl + j]));
            let (v1, q1) = (newer[o_tm + t + j], newer[o_tm + 2 * t + j]);
            let raw = block[b_wj + j];
            let f = decay_into(f, raw, w1);
            let w2 = f * raw;
            if no_weight(w2) {
                out[mj].copy_from_slice(m1.hi);
                out[ml].copy_from_slice(m1.lo);
                out[cj].copy_from_slice(c1);
                out[o_wj + j] = w1;
                (out[o_my + j], out[o_yl + j]) = y1;
                out[o_nj + j] = newer[o_nj + j];
                (0..3).for_each(|i| out[o_tm + i * t + j] = newer[o_tm + i * t + j]);
                continue;
            }
            let (m2, c2) = if is_row {
                let (hi, lo) = (&block[b_mj..b_mj + k], &[][..]);
                (Means { hi, lo }, &[][..])
            } else {
                let of = |from: usize| &block[from + j * k..from + (j + 1) * k];
                let (hi, lo) = (of(b_mj), of(b_ml));
                (Means { hi, lo }, of(b_c))
            };
            let (y2, v2, q2, rows) = if is_row {
                ((block[b_my + j], 0.0), 0.0, raw * raw, 1)
            } else {
                (
                    (block[b_my + j], block[b_yl + j]),
                    block[b_tm + t + j],
                    block[b_tm + 2 * t + j],
                    block[b_nj + j].to_bits(),
                )
            };
            out[o_nj + j] = count(newer[o_nj + j], rows);
            out[o_tm + 2 * t + j] = f * f * q2 + q1;
            if no_weight(w1) {
                out[mj].copy_from_slice(m2.hi);
                copy_or_zero(&mut out[ml], m2.lo);
                if is_row {
                    out[cj].fill(0.0);
                } else {
                    out[cj].copy_from_slice(c2);
                }
                out[o_wj + j] = w2;
                (out[o_my + j], out[o_yl + j]) = y2;
                out[o_tm + j] = y2.0;
                out[o_tm + t + j] = v2;
                continue;
            }
            let w = w1 + w2;
            let (a, b) = (w1 / w, w2 / w);
            let dy = difference(y1, y2);
            differences(dz, m1, m2);
            let (his, los) = out.split_at_mut(ml.start);
            pooled_means((&mut his[mj], &mut los[..k]), (m1, m2), dz, a, b);
            pool_cross(&mut out[cj], c1, c2, dz, (a, b), dy);
            let y = pooled_mean(y1, y2, dy, a, b);
            out[o_wj + j] = w;
            (out[o_my + j], out[o_yl + j]) = y;
            out[o_tm + j] = y.0;
            out[o_tm + t + j] = pooled_variance(a * v1 + b * v2, dy, y1.0, y2.0, a, b);
        }
        let (w1, w2) = (newer[o_w], f * block[b_w]);
        let (m1, m2) = (&newer[o_m..o_m + k], &block[b_m..b_m + k]);
        let m = &mut out[o_m..o_m + k];
        if no_weight(w2) {
            m.copy_from_slice(m1);
            (out[o_w], out[o_n]) = (w1, newer[o_n]);
            return;
        }
        if no_weight(w1) {
            m.copy_from_slice(m2);
        } else {
            let w = w1 + w2;
            let (a, b) = (w1 / w, w2 / w);
            for ((m, &m1), &m2) in m.iter_mut().zip(m1).zip(m2) {
                *m = pooled_mean((m1, 0.0), (m2, 0.0), m2 - m1, a, b).0;
            }
        }
        out[o_w] = w1 + w2;
        out[o_n] = count(newer[o_n], block[b_n].to_bits());
    };
    if k <= 16 {
        pool(&mut [0.0; 16][..k]);
    } else {
        pool(&mut vec![0.0; k]);
    }
    Some((used, (b_words, its.len() - b_rest.len())))
}

/// The window's rows that the live sums do not hold, as the two sums they
/// are kept in ([`crate::Stacks::parts`]), for a reader that needs weights
/// and counts alone: each is the number [`AccView::set_pooled`] forms, to
/// the bit.
#[derive(Clone, Copy)]
pub(crate) struct Older<'a> {
    /// The older part, with the decay to `to` or, where there is none, to
    /// the last learned row.
    first: (&'a AccSnap, f64),
    /// The newer, with the decay to the last learned row.
    to: Option<(&'a AccSnap, f64)>,
}

/// A weight, the sum of its squares and a count of rows.
type Counts = (f64, Option<f64>, u64);

/// The weights of two sets of rows added, the earlier's decayed by `f`.
fn add_counts((w1, q1, n1): Counts, f: f64, (w2, q2, n2): Counts) -> Counts {
    let f = decay_into(f, w1, w2);
    if no_weight(f * w1) {
        return (w2, q2, n2);
    }
    (f * w1 + w2, pool::pooled_square(q1, f, q2), n1 + n2)
}

/// Kish's size of a window's rows: their count where the squares are below
/// the doubles beside a weight that is not.
pub(super) fn kish_of((w, q, rows): Counts) -> Option<f64> {
    let q = q?;
    if no_weight(w) {
        None
    } else if q < f64::MIN_POSITIVE {
        Some(rows as f64)
    } else {
        crate::sqsum::count(w, q, 0)
    }
}

impl<'a> Older<'a> {
    /// `None` where the live sums hold every row of weight.
    pub(crate) fn of(
        front: Option<(&'a AccSnap, f64)>,
        run: Option<(&'a AccSnap, f64)>,
    ) -> Option<Self> {
        let older = match (front, run) {
            (Some(first), to) => Self { first, to },
            (None, Some(first)) => Self { first, to: None },
            (None, None) => return None,
        };
        let (w, f) = match older.to {
            None => (older.first.0.cross.w, older.first.1),
            Some((s, f)) => (older.first.1 * older.first.0.cross.w + s.cross.w, f),
        };
        (!no_weight(f * w)).then_some(older)
    }

    /// What `of` reads of each part and `live`, added.
    fn sum(&self, of: impl Fn(&AccSnap) -> Counts, live: Counts) -> Counts {
        let (first, f) = (of(self.first.0), self.first.1);
        match self.to {
            None => add_counts(first, f, live),
            Some((s, to)) => add_counts(add_counts(first, f, of(s)), to, live),
        }
    }

    /// The window's weight over every row.
    pub(crate) fn weight(&self, acc: &Acc) -> f64 {
        let (s, f) = self.first;
        let (w, f) = match self.to {
            None => (s.cross.w, f),
            Some((run, to)) => (f * s.cross.w + run.cross.w, to),
        };
        f * w + acc.cross.w
    }

    /// Target `j`'s weight in the window.
    #[inline]
    pub(crate) fn weight_of(&self, acc: &Acc, j: usize) -> f64 {
        self.sum(|s| (s.wj[j], None, 0), (acc.wj[j], None, 0)).0
    }

    /// The weight, squares and rows of the Gram target `j` reads.
    fn gram_counts(&self, acc: &Acc, j: usize) -> Counts {
        let live = &acc.grams.grams[acc.grams.of[j]];
        self.sum(
            |s| {
                s.gram_of(j)
                    .map_or((0.0, Some(0.0), 0), |g| (g.w, g.q, g.rows.unwrap_or(0)))
            },
            (live.n_eff(), live.q_sum(), live.rows_learned()),
        )
    }

    /// The weight of the Gram target `j` reads.
    #[cfg(test)]
    pub(crate) fn gram_weight(&self, acc: &Acc, j: usize) -> f64 {
        self.gram_counts(acc, j).0
    }

    /// Kish's size of the Gram target `j` reads: `None` where no row of it is
    /// in the window.
    pub(crate) fn gram_kish(&self, acc: &Acc, j: usize) -> Option<f64> {
        kish_of(self.gram_counts(acc, j))
    }

    /// Kish's size of target `j`'s own rows.
    pub(crate) fn target_kish(&self, acc: &Acc, j: usize) -> Option<f64> {
        let of = |s: &AccSnap| {
            let (q, n) = s.target_counts(j).map_or((None, 0), |(q, n)| (Some(q), n));
            (s.wj[j], q, n)
        };
        let live = (acc.wj[j], Some(acc.tm.q_value(j)), acc.cross.nj[j]);
        kish_of(self.sum(of, live))
    }

    /// The rows of positive weight it holds.
    pub(crate) fn rows(&self) -> u64 {
        self.first.0.cross.n + self.to.map_or(0, |(s, _)| s.cross.n)
    }

    /// Those of target `j`.
    pub(crate) fn rows_of(&self, j: usize) -> u64 {
        let of = |s: &AccSnap| match s.row {
            Some(_) => u64::from(s.wj[j] > 0.0),
            None => s.cross.nj[j],
        };
        of(self.first.0) + self.to.map_or(0, |(s, _)| of(s))
    }

    /// Per target, whether its variance is lost: the state was saved before
    /// the window's sums were its own, and could not read it. `None` where
    /// none is.
    #[cold]
    pub(crate) fn lost(&self, t: usize) -> Option<Vec<bool>> {
        let parts = || std::iter::once(self.first.0).chain(self.to.map(|(s, _)| s));
        let lost: Vec<bool> = (0..t).map(|j| parts().any(|s| s.lost(j))).collect();
        lost.contains(&true).then_some(lost)
    }
}

impl Grams {
    /// Part the targets that the row `y` parts, before it is learned: the
    /// absent ones take a copy of the Gram they shared.
    fn part(&mut self, y: &[Option<f64>]) {
        for g in 0..self.grams.len() {
            let here = |j: usize| self.of[j] == g;
            let any = |present: bool| (0..y.len()).any(|j| here(j) && y[j].is_some() == present);
            if !(any(true) && any(false)) {
                continue;
            }
            let id = self.grams.len();
            self.grams.push(self.grams[g].clone());
            for (o, yj) in self.of.iter_mut().zip(y) {
                if *o == g && yj.is_none() {
                    *o = id;
                }
            }
        }
    }
}

impl Acc {
    /// Part the targets a row of weight `w` parts, as learning it does, so
    /// that a window may take it before these sums do.
    #[inline]
    pub(crate) fn part(&mut self, y: &[Option<f64>], w: f64, gaps: TargetGaps) {
        if gaps == TargetGaps::OwnRows && w > 0.0 && y.len() > 1 {
            self.grams.part(y);
        }
    }

    /// Hold no row, the targets parted as they are.
    pub(crate) fn clear_rows(&mut self) {
        self.grams.grams.iter_mut().for_each(EwCov::clear_rows);
        self.wj.fill(0.0);
        let (t, k) = (self.wj.len(), self.cross.m.len());
        Cross::reset(&mut self.cross, t, k);
        self.tm.clear_rows();
        self.held = Held::default();
    }
}

/// Read target `j`'s variance as none where it is inside the rounding a
/// state's sums brought. Whether it is lost and not 0: a covariance of the
/// target's, one of `c` at its weight `w`, is above every rounding it can
/// hold, which says that the target did move, and that its variance alone
/// lost its digits, to a value far off that has left the window (docs/PLAN.md
/// task 981).
#[cold]
fn judge_target(
    tm: &mut TargetMoments,
    j: usize,
    (c, w): (&[f64], f64),
    bounds: Bounds<'_>,
    f: f64,
) -> bool {
    use crate::window::inside;
    if !(w > 0.0 && inside(tm.vars()[j], w, f * bounds.y)) {
        return false;
    }
    tm.no_spread(j);
    (c.iter().zip(bounds.c)).any(|(c, &b)| c.abs() > 0.0 && !inside(c.abs(), w, f * b))
}

impl AccView {
    /// The accumulators of `live`'s rows and of `older`'s, which came before
    /// them and whose weights have decayed by `f`, written over what `self`
    /// holds. `rounding` is what the older rows' can hold
    /// ([`crate::Stacks::rounding`], a state's [`Bounds`]).
    pub(crate) fn set_pooled(
        &mut self,
        live: &Acc,
        older: &AccSnap,
        f: f64,
        rounding: Option<(f64, &[f64])>,
    ) {
        let (t, k) = (live.wj.len(), live.cross.m.len());
        let Self {
            grams,
            wj,
            cross,
            tm,
            lost,
            ..
        } = self;
        if grams.len() != live.grams.grams.len() {
            grams.clone_from(&live.grams.grams);
        }
        for (g, (out, own)) in grams.iter_mut().zip(&live.grams.grams).enumerate() {
            let reader = live.grams.of.iter().position(|&o| o == g);
            match reader.and_then(|j| older.gram_of(j)) {
                Some(m) => out.set_pooled(own, m, decay_into(f, m.w, own.n_eff())),
                None => out.clone_from(own),
            }
            if let (Some(j), Some((f, bounds))) = (reader, rounding) {
                out.judge(Bounds::of(bounds, k, j).z, f);
            }
        }
        if !cross.has_shape(t, k, Lows::All) {
            *cross = Cross::new(t, k);
        }
        wj.clear();
        lost.clear();
        lost.resize(t, false);
        let tm = tm.get_or_insert_with(|| TargetMoments::new(t));
        if tm.means().len() != t {
            *tm = TargetMoments::new(t);
        }
        let own = &live.cross;
        for j in 0..t {
            let f = decay_into(f, older.wj[j], live.wj[j]);
            let (w1, w2) = (f * older.wj[j], live.wj[j]);
            if no_weight(w1) {
                wj.push(w2);
                cross.nj[j] = own.nj[j];
                (cross.my[j], cross.my_lo[j]) = (own.my[j], own.my_lo[j]);
                cross.mj[j].copy_from_slice(&own.mj[j]);
                cross.mj_lo[j].copy_from_slice(&own.mj_lo[j]);
                cross.c[j].copy_from_slice(&own.c[j]);
                tm.set_from(j, &live.tm);
            } else {
                let w = w1 + w2;
                wj.push(w);
                let (a, b) = (w1 / w, w2 / w);
                let y1 = (older.cross.my[j], older.cross.my_lo[j]);
                let y2 = (own.my[j], own.my_lo[j]);
                let dy = difference(y1, y2);
                cross.nj[j] = own.nj[j] + older.cross.nj[j];
                let y = pooled_mean(y1, y2, dy, a, b);
                (cross.my[j], cross.my_lo[j]) = y;
                let v = a * b * dy;
                let (mj, lo) = (&mut cross.mj[j][..k], &mut cross.mj_lo[j][..k]);
                let c = &mut cross.c[j][..k];
                let (m1, lo1) = (&older.cross.mj[j][..k], &older.cross.mj_lo[j][..k]);
                let c1 = &older.cross.c[j][..k];
                let (m2, lo2, c2) = (&own.mj[j][..k], &own.mj_lo[j][..k], &own.c[j][..k]);
                for i in 0..k {
                    let (from, to) = ((m1[i], lo1[i]), (m2[i], lo2[i]));
                    let dz = difference(from, to);
                    c[i] = (a * c1[i] + b * c2[i]) + v * dz;
                    (mj[i], lo[i]) = pooled_mean(from, to, dz, a, b);
                }
                let then = older.tm.as_ref();
                let (v1, q1) = then.map_or((f64::NAN, 0.0), |t| (t.vars()[j], t.q()[j]));
                let was = a * v1 + b * live.tm.vars()[j];
                let var = pooled_variance(was, dy, y1.0, y2.0, a, b);
                lost[j] = var.is_nan();
                // The solver's own, whose floors and stopping rules read a
                // spread it cannot tell as none.
                let var = if var.is_nan() { 0.0 } else { var };
                tm.set(j, y, var, f * f * q1 + live.tm.q_value(j));
            }
            // A slot with no spread over the rows of the Gram the target
            // reads has none over the target's, and a target with none has no
            // covariance with any slot (Cauchy-Schwarz): zero exactly, where
            // two means a rounding apart leave a remainder that a ridge
            // divides by its penalty. A target whose variance alone is lost
            // did move, so its covariances are kept.
            let gram = &grams[live.grams.of[j]];
            for (i, c) in cross.c[j].iter_mut().enumerate() {
                if gram.var(i) == 0.0 {
                    *c = 0.0;
                }
            }
            if let Some((f, bounds)) = rounding {
                lost[j] |= judge_target(tm, j, (&cross.c[j], wj[j]), Bounds::of(bounds, k, j), f);
            }
            if tm.vars()[j] == 0.0 && !lost[j] {
                cross.c[j].fill(0.0);
            }
        }
        let (w1, w2) = (f * older.cross.w, own.w);
        cross.w = w1 + w2;
        cross.n = own.n + older.cross.n;
        let (a, b) = (w1 / cross.w, w2 / cross.w);
        for (i, &m1) in older.cross.m.iter().enumerate() {
            let (m1, m2) = ((m1, 0.0), (own.m[i], own.m_lo[i]));
            let d = difference(m1, m2);
            (cross.m[i], cross.m_lo[i]) = pooled_mean(m1, m2, d, a, b);
        }
    }

    /// Per target, whether its variance is lost; `None` where none is.
    pub(crate) fn lost(&self) -> Option<Vec<bool>> {
        self.lost.contains(&true).then(|| self.lost.clone())
    }

    /// The target moments as they are exported: a target with no row in the
    /// window has none, NaN, and a variance that is lost reads NaN, not 0.
    pub(crate) fn exported_moments(&self) -> Option<TargetMoments> {
        let mut tm = self.tm.clone()?;
        for (j, &lost) in self.lost.iter().enumerate() {
            if lost {
                tm.lose_var(j);
            }
        }
        tm.none_without_rows(&self.wj);
        Some(tm)
    }
}

impl AccSnap {
    #[cfg(test)]
    pub(crate) fn has_target_moments(&self) -> bool {
        self.tm.is_some()
    }

    /// The window's sums that a state saved before they were its own holds
    /// as a difference: `acc`, every row so far, less `old`, every row before
    /// one of its blocks, `f` the decay since. The targets are parted as
    /// `acc`'s are. `bounds` ([`Bounds`]) are raised to the rounding in them.
    pub(crate) fn of_prefix(acc: &Acc, old: &AccSnap, f: f64, bounds: &mut [f64]) -> Self {
        let Some(super::prefix::Since {
            grams,
            wj,
            mut cross,
            mut tm,
        }) = acc.since(old, f, bounds)
        else {
            return Self::held(acc, 1.0);
        };
        let since = |now: u64, then: u64| now.saturating_sub(then);
        let of = &acc.grams.of;
        let grams = grams
            .iter()
            .zip(&acc.grams.grams)
            .enumerate()
            .map(|(g, (cut, live))| {
                let none = || Moments::none(live.k());
                let Some(cut) = cut else { return none() };
                let held = Moments::held(cut, 1.0);
                if no_weight(held.w) {
                    return none();
                }
                let then = acc.grams.ancestor(g, &old.grams.of, &old.grams.grams);
                let rows = then.and_then(|m| m.rows).unwrap_or(0);
                Moments {
                    rows: Some(since(live.rows_learned(), rows)),
                    ..held
                }
            });
        let grams = grams.collect();
        for (j, &w) in wj.iter().enumerate() {
            cross.nj[j] = if w > 0.0 {
                since(acc.cross.nj[j], old.cross.nj[j])
            } else {
                0
            };
        }
        cross.n = if cross.w > 0.0 {
            since(acc.cross.n, old.cross.n)
        } else {
            0
        };
        cross.m_lo = Vec::new();
        if let Some(tm) = tm.as_mut() {
            tm.zero_without_rows(&wj);
        }
        Self {
            grams: GramsSnap {
                grams,
                of: of.clone(),
            },
            wj,
            cross,
            tm,
            row: None,
        }
    }
}
