//! Two sets of weighted moments pooled into one: what a window reads its
//! covariance by ([`crate::Stacks`]). With `W1, m1, C1` and `W2, m2, C2` the
//! weights, means and mean-form co-moments of two sets of rows,
//!
//! ```text
//! W = W1 + W2,   a = W1/W,   b = W2/W,   d = m2 - m1
//! m = m1 + b d,  C = a C1 + b C2 + a b d dᵀ
//! ```
//!
//! Every term of a variance is above 0, so nothing cancels and the relative
//! error of a pooling is a few roundings. A column held at one value over
//! both sets has `d = 0` and no co-moment in either, so its pooled variance
//! and covariances are exactly 0. The mean is formed from the heavier side,
//! so a far set that has all but faded costs the other none of its digits.
//!
//! Each mean is a pair of doubles ([`crate::comp`]), as an accumulator's is:
//! `d = (m2 - m1) + (lo2 - lo1)`. In one double a mean of `r` spreads from 0
//! is off by up to `r ε/2` of a spread, a variance takes `2 a b d` times
//! that, and the next pooling starts from both, so the error of a window of a
//! hundred blocks at `r = 1e6` was some `1e-11` of its variance.

use super::*;
use crate::window::{Aggregate, Closed, Live, Moments, Offer, Pack, Packer, Stacks};

/// `out = a c1 + b c2 + (a b) d dᵀ` over a packed lower triangle.
struct PoolLanes<'a> {
    out: &'a mut [f64],
    c1: &'a [f64],
    c2: &'a [f64],
    d: &'a [f64],
    a: f64,
    b: f64,
}

impl pulp::WithSimd for PoolLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) {
        let Self {
            out,
            c1,
            c2,
            d,
            a,
            b,
        } = self;
        let tri = row_at(d.len());
        let (mut out, mut c1, mut c2) = (&mut out[..tri], &c1[..tri], &c2[..tri]);
        let (va, vb, ab) = (simd.splat_f64s(a), simd.splat_f64s(b), a * b);
        for (i, &di) in d.iter().enumerate() {
            let ab_di = ab * di;
            let v = simd.splat_f64s(ab_di);
            let (row, rest) = std::mem::take(&mut out).split_at_mut(i + 1);
            out = rest;
            let (r1, rest) = c1.split_at(i + 1);
            c1 = rest;
            let (r2, rest) = c2.split_at(i + 1);
            c2 = rest;
            let (ov, ot) = S::as_mut_simd_f64s(row);
            let (v1, t1) = S::as_simd_f64s(r1);
            let (v2, t2) = S::as_simd_f64s(r2);
            let (dv, dt) = S::as_simd_f64s(&d[..=i]);
            for (((o, &x), &y), &dj) in ov.iter_mut().zip(v1).zip(v2).zip(dv) {
                let held = simd.add_f64s(simd.mul_f64s(va, x), simd.mul_f64s(vb, y));
                *o = simd.add_f64s(held, simd.mul_f64s(v, dj));
            }
            for (((o, &x), &y), &dj) in ot.iter_mut().zip(t1).zip(t2).zip(dt) {
                *o = (a * x + b * y) + ab_di * dj;
            }
        }
    }
}

/// [`PoolLanes`] at the side `K`, fixed when compiled.
#[inline(never)]
fn pool_fixed<const K: usize>(out: &mut [f64], c1: &[f64], c2: &[f64], d: &[f64], a: f64, b: f64) {
    let (d, _) = d
        .split_first_chunk::<K>()
        .expect("a difference for every feature");
    let tri = K * (K + 1) / 2;
    let (out, c1, c2) = (&mut out[..tri], &c1[..tri], &c2[..tri]);
    let ab = a * b;
    let mut at = 0;
    for (i, &di) in d.iter().enumerate() {
        let ab_di = ab * di;
        let to = at + i + 1;
        for (((o, &x), &y), &dj) in out[at..to]
            .iter_mut()
            .zip(&c1[at..to])
            .zip(&c2[at..to])
            .zip(d.iter())
        {
            *o = (a * x + b * y) + ab_di * dj;
        }
        at = to;
    }
}

/// `out = a c1 + b c2 + (a b) d dᵀ` over a packed lower triangle, at a side
/// fixed when compiled where that is faster, as [`rank_one_rows`] is.
fn pool_rows(out: &mut [f64], c1: &[f64], c2: &[f64], d: &[f64], a: f64, b: f64) {
    match d.len() {
        1 => pool_fixed::<1>(out, c1, c2, d, a, b),
        2 => pool_fixed::<2>(out, c1, c2, d, a, b),
        3 => pool_fixed::<3>(out, c1, c2, d, a, b),
        4 => pool_fixed::<4>(out, c1, c2, d, a, b),
        5 => pool_fixed::<5>(out, c1, c2, d, a, b),
        6 => pool_fixed::<6>(out, c1, c2, d, a, b),
        7 => pool_fixed::<7>(out, c1, c2, d, a, b),
        8 => pool_fixed::<8>(out, c1, c2, d, a, b),
        9 => pool_fixed::<9>(out, c1, c2, d, a, b),
        10 => pool_fixed::<10>(out, c1, c2, d, a, b),
        11 => pool_fixed::<11>(out, c1, c2, d, a, b),
        12 => pool_fixed::<12>(out, c1, c2, d, a, b),
        _ => crate::shrink::dispatch_simd(PoolLanes {
            out,
            c1,
            c2,
            d,
            a,
            b,
        }),
    }
}

/// `out = a c + (a b) d dᵀ` over a packed lower triangle: [`rank_one_rows`]
/// written elsewhere than where it reads, to the same bits.
struct RankOneLanes<'a> {
    out: &'a mut [f64],
    c: &'a [f64],
    d: &'a [f64],
    a: f64,
    ab: f64,
}

impl pulp::WithSimd for RankOneLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) {
        let Self { out, c, d, a, ab } = self;
        let tri = row_at(d.len());
        let (mut out, mut c) = (&mut out[..tri], &c[..tri]);
        let va = simd.splat_f64s(a);
        for (i, &di) in d.iter().enumerate() {
            let ab_di = ab * di;
            let v = simd.splat_f64s(ab_di);
            let (row, rest) = std::mem::take(&mut out).split_at_mut(i + 1);
            out = rest;
            let (own, rest) = c.split_at(i + 1);
            c = rest;
            let (ov, ot) = S::as_mut_simd_f64s(row);
            let (cv, ct) = S::as_simd_f64s(own);
            let (dv, dt) = S::as_simd_f64s(&d[..=i]);
            for ((o, &x), &dj) in ov.iter_mut().zip(cv).zip(dv) {
                *o = simd.add_f64s(simd.mul_f64s(va, x), simd.mul_f64s(v, dj));
            }
            for ((o, &x), &dj) in ot.iter_mut().zip(ct).zip(dt) {
                *o = a * x + ab_di * dj;
            }
        }
    }
}

/// [`RankOneLanes`] at the side `K`, fixed when compiled.
#[inline(always)]
fn rank_one_out_fixed<const K: usize>(out: &mut [f64], c: &[f64], d: &[f64], a: f64, ab: f64) {
    let (d, _) = d
        .split_first_chunk::<K>()
        .expect("a difference for every feature");
    let tri = K * (K + 1) / 2;
    let (out, c) = (&mut out[..tri], &c[..tri]);
    let mut at = 0;
    for (i, &di) in d.iter().enumerate() {
        let ab_di = ab * di;
        let to = at + i + 1;
        for ((o, &x), &dj) in out[at..to].iter_mut().zip(&c[at..to]).zip(d.iter()) {
            *o = a * x + ab_di * dj;
        }
        at = to;
    }
}

fn rank_one_out(out: &mut [f64], c: &[f64], d: &[f64], a: f64, b: f64) {
    let ab = a * b;
    match d.len() {
        1 => rank_one_out_fixed::<1>(out, c, d, a, ab),
        2 => rank_one_out_fixed::<2>(out, c, d, a, ab),
        3 => rank_one_out_fixed::<3>(out, c, d, a, ab),
        4 => rank_one_out_fixed::<4>(out, c, d, a, ab),
        5 => rank_one_out_fixed::<5>(out, c, d, a, ab),
        6 => rank_one_out_fixed::<6>(out, c, d, a, ab),
        7 => rank_one_out_fixed::<7>(out, c, d, a, ab),
        8 => rank_one_out_fixed::<8>(out, c, d, a, ab),
        _ => crate::shrink::dispatch_simd(RankOneLanes { out, c, d, a, ab }),
    }
}

/// A variance takes a difference of means within a rounding of them as none
/// ([`crate::comp::resolved`]), as the accumulator's own step does. `was` is
/// `a C1 + b C2` of the variance.
#[inline]
pub(crate) fn pooled_variance(was: f64, d: f64, m1: f64, m2: f64, a: f64, b: f64) -> f64 {
    let r = crate::comp::resolved(d, m2, m1);
    was + a * b * r * r
}

/// The difference `m2 - m1` of two means, each a pair.
#[inline]
pub(crate) fn difference((m1, lo1): (f64, f64), (m2, lo2): (f64, f64)) -> f64 {
    (m2 - m1) + (lo2 - lo1)
}

/// The mean of two sets pooled, formed from the heavier side: each mean a
/// pair, `d` their [`difference`].
#[inline]
pub(crate) fn pooled_mean(m1: (f64, f64), m2: (f64, f64), d: f64, a: f64, b: f64) -> (f64, f64) {
    let (mut hi, mut lo) = if a >= b { m1 } else { m2 };
    let step = if a >= b { b * d } else { -(a * d) };
    crate::comp::add(&mut hi, &mut lo, step);
    (hi, lo)
}

/// The means of a set of rows and what each leaves out, `lo` empty in a row
/// alone, whose values are its means.
#[derive(Clone, Copy)]
pub(crate) struct Means<'a> {
    pub(crate) hi: &'a [f64],
    pub(crate) lo: &'a [f64],
}

impl<'a> Means<'a> {
    /// `n` means from the head of `words`, their low parts after them where
    /// `low` says so, and the words that follow.
    #[inline]
    pub(crate) fn of(words: &'a [f64], n: usize, low: bool) -> (Self, &'a [f64]) {
        let (hi, rest) = words.split_at(n);
        let (lo, rest) = rest.split_at(if low { n } else { 0 });
        (Self { hi, lo }, rest)
    }

    /// The columns of `r` alone. Not a row's alone.
    #[inline]
    pub(crate) fn part(self, r: std::ops::Range<usize>) -> Self {
        Self {
            hi: &self.hi[r.clone()],
            lo: &self.lo[r],
        }
    }

    #[inline]
    pub(crate) fn get(&self, i: usize) -> (f64, f64) {
        (self.hi[i], self.lo.get(i).copied().unwrap_or(0.0))
    }
}

/// [`difference`] for every column, and whether any is a rounding of the
/// means and not 0 ([`pooled_variance`]). `m1` is not a row's alone.
#[inline]
pub(crate) fn differences(d: &mut [f64], m1: Means<'_>, m2: Means<'_>) -> bool {
    let k = d.len();
    let (hi1, lo1, hi2) = (&m1.hi[..k], &m1.lo[..k], &m2.hi[..k]);
    let mut near = false;
    let mut of = |d: f64, m1: f64, m2: f64| {
        near |= (d != 0.0) & (d.abs() <= crate::comp::threshold(m2, m1));
        d
    };
    if m2.lo.is_empty() {
        for i in 0..k {
            d[i] = of((hi2[i] - hi1[i]) + (0.0 - lo1[i]), hi1[i], hi2[i]);
        }
    } else {
        let lo2 = &m2.lo[..k];
        for i in 0..k {
            d[i] = of((hi2[i] - hi1[i]) + (lo2[i] - lo1[i]), hi1[i], hi2[i]);
        }
    }
    near
}

/// [`pooled_mean`] of every column into `hi` and `lo`, `d` the
/// [`differences`].
#[inline]
pub(crate) fn pooled_means(
    (hi, lo): (&mut [f64], &mut [f64]),
    (m1, m2): (Means<'_>, Means<'_>),
    d: &[f64],
    a: f64,
    b: f64,
) {
    // [`crate::comp::add`] of each step to the heavier side's pair.
    let k = d.len();
    let (hi, lo) = (&mut hi[..k], &mut lo[..k]);
    if a >= b {
        let (from, low) = (&m1.hi[..k], &m1.lo[..k]);
        for i in 0..k {
            (hi[i], lo[i]) = stepped(from[i], b * d[i] + low[i]);
        }
    } else if m2.lo.is_empty() {
        let from = &m2.hi[..k];
        for i in 0..k {
            (hi[i], lo[i]) = stepped(from[i], -(a * d[i]) + 0.0);
        }
    } else {
        let (from, low) = (&m2.hi[..k], &m2.lo[..k]);
        for i in 0..k {
            (hi[i], lo[i]) = stepped(from[i], -(a * d[i]) + low[i]);
        }
    }
}

/// `m + y` as a pair, `|y| <= |m|`.
#[inline(always)]
pub(crate) fn stepped(m: f64, y: f64) -> (f64, f64) {
    let hi = m + y;
    (hi, y - (hi - m))
}

/// Whether a weight is of no row.
#[inline]
pub(crate) fn no_weight(w: f64) -> bool {
    w.is_nan() || w <= 0.0
}

/// The sum of squared weights of two sets, the first's scaled by `f²`.
#[inline]
pub(crate) fn pooled_square(q1: Option<f64>, f: f64, q2: Option<f64>) -> Option<f64> {
    Some(f * f * q1? + q2?)
}

/// The bytes a budget counts of one entry of a window over `k` features: a
/// weight, a row count, a sum of squares, the means, each a pair, and the
/// whole matrix, and the prior's share where there is a prior. A row alone is counted as
/// the sums it becomes.
#[inline]
pub(crate) fn entry_bytes(k: usize, prior: bool) -> usize {
    (3 + usize::from(prior) + 2 * k + k * k) * std::mem::size_of::<f64>()
}

/// The low parts `from` written over `out`, 0 where a row alone has none.
#[inline]
pub(crate) fn copy_or_zero(out: &mut [f64], from: &[f64]) {
    if from.is_empty() {
        out.fill(0.0);
    } else {
        out.copy_from_slice(from);
    }
}

/// `v` written over `out`, whose room is reused.
#[inline]
pub(crate) fn set(out: &mut Vec<f64>, v: &[f64]) {
    out.clear();
    out.extend_from_slice(v);
}

impl Moments {
    /// Sums of no row over `k` columns.
    pub(crate) fn none(k: usize) -> Self {
        Self {
            w: 0.0,
            m: vec![0.0; k],
            m_lo: vec![0.0; k],
            c: LowerTriangle::zeros(k),
            rows: Some(0),
            q: Some(0.0),
            ql: None,
            prior: None,
        }
    }

    /// `cov`'s own sums decayed by `lam`, as an entry of a window whose sums
    /// they are.
    pub(crate) fn held(cov: &EwCov, lam: f64) -> Self {
        let mut out = Self {
            w: 0.0,
            m: Vec::new(),
            m_lo: Vec::new(),
            c: crate::LowerTriangle::default(),
            rows: None,
            q: None,
            ql: None,
            prior: None,
        };
        out.set_held(cov, lam);
        out
    }

    /// [`Self::held`] written over these, whose room is reused.
    pub(crate) fn set_held(&mut self, cov: &EwCov, lam: f64) {
        let Self {
            w,
            m,
            m_lo,
            c,
            rows,
            q,
            ql,
            prior,
        } = self;
        *w = cov.n_eff() * lam;
        set(m, cov.means());
        set(m_lo, cov.means_lo());
        c.clone_from(cov.comoments());
        *rows = Some(cov.rows_learned());
        *q = cov.q_sum().map(|q| q * lam * lam);
        *ql = None;
        *prior = (cov.precision_prior > 0.0).then_some(cov.precision_scale);
    }

    /// Whether this is a row alone: its own mean, and no co-moment, which
    /// are not kept.
    fn is_row(&self) -> bool {
        self.c.is_empty() && !self.m.is_empty()
    }

    /// The means, each a pair.
    pub(crate) fn pairs(&self) -> Means<'_> {
        Means {
            hi: &self.m,
            lo: &self.m_lo,
        }
    }

    /// Whether this is an entry a window over `k` slots holds, a row alone
    /// only where `row` says one may stand.
    pub(crate) fn fits(&self, k: usize, row: bool, prior: bool) -> bool {
        self.m.len() == k
            && (self.c.len() == k * k && self.m_lo.len() == k
                || row && self.is_row() && self.m_lo.is_empty())
            && self.w.is_finite()
            && self.w >= 0.0
            && self.q.is_none_or(|q| q.is_finite() && q >= 0.0)
            && self.rows.is_some()
            && self.ql.is_none()
            && self.prior.is_some() == prior
    }

    /// A row alone's co-moments and low parts written out, all 0, for sums
    /// to be added to.
    pub(crate) fn fill(&mut self) {
        if self.is_row() {
            self.m_lo = vec![0.0; self.m.len()];
            self.c = LowerTriangle::zeros(self.m.len());
        }
    }
}

impl Aggregate for Moments {
    fn pool_in(&mut self, other: &Self, f: &[f64], older: bool) {
        let f = f.first().copied().unwrap_or(1.0);
        let k = self.m.len();
        self.fill();
        let (w1, w2) = (self.w, f * other.w);
        if no_weight(w2) || other.m.len() != k {
            return;
        }
        let rows = self.rows.unwrap_or(0) + other.rows.unwrap_or(0);
        let w = w1 + w2;
        self.q = pooled_square(other.q, f, self.q);
        self.rows = Some(rows);
        if no_weight(w1) {
            self.w = w2;
            self.m.copy_from_slice(&other.m);
            copy_or_zero(&mut self.m_lo, &other.m_lo);
            if other.is_row() {
                self.c.packed_mut().fill(0.0);
            } else {
                self.c.copy_from_packed(other.c.packed());
            }
            self.prior = other.prior;
            return;
        }
        let (a, b) = (w1 / w, w2 / w);
        self.w = w;
        self.prior = if older {
            other.prior.map(|s| b * s)
        } else {
            self.prior.map(|s| a * s)
        };
        crate::scratch::with_borrow_mut(&DIFF, |d| {
            d.resize(k, 0.0);
            let resolved = differences(d, self.pairs(), other.pairs());
            let was: Vec<f64> = if resolved {
                let other_c = |i: usize| {
                    if other.is_row() {
                        0.0
                    } else {
                        other.c.packed()[row_at(i) + i]
                    }
                };
                (0..k)
                    .map(|i| a * self.c.packed()[row_at(i) + i] + b * other_c(i))
                    .collect()
            } else {
                Vec::new()
            };
            let c = self.c.packed_mut();
            if other.is_row() {
                rank_one_rows(c, k, d, a, b);
            } else {
                let mut rows = c;
                let mut theirs = other.c.packed();
                for (i, &di) in d.iter().enumerate() {
                    let ab_di = a * b * di;
                    let (row, rest) = std::mem::take(&mut rows).split_at_mut(i + 1);
                    rows = rest;
                    let (own, rest) = theirs.split_at(i + 1);
                    theirs = rest;
                    for ((c, &o), &dj) in row.iter_mut().zip(own).zip(d.iter()) {
                        *c = (a * *c + b * o) + ab_di * dj;
                    }
                }
            }
            for (i, &was) in was.iter().enumerate() {
                self.c.packed_mut()[row_at(i) + i] =
                    pooled_variance(was, d[i], self.m[i], other.m[i], a, b);
            }
            let (theirs, lows) = (other.pairs(), self.m.iter_mut().zip(&mut self.m_lo));
            for (i, ((m, lo), &d)) in lows.zip(d.iter()).enumerate() {
                (*m, *lo) = pooled_mean((*m, *lo), theirs.get(i), d, a, b);
            }
        });
    }

    fn emptied(&self) -> Self {
        Self {
            prior: self.prior,
            ..Self::none(self.m.len())
        }
    }

    fn pool_words(
        out: &mut [f64],
        (newer, of): (&[f64], &[usize]),
        (block, its): (&[f64], &[usize]),
        f: &[f64],
    ) -> bool {
        // The dimensions `Moments` writes: the means', their low parts', the
        // triangle's form and side, and which of the row count, the squares,
        // their low part and the prior's share are there.
        let (&[k, low, 0, side, 1, 1, 0, prior], &[k2, low2, 0, side2, 1, 1, 0, prior2]) =
            (of, its)
        else {
            return false;
        };
        let whole = [low, side] == [k, k] && ([low2, side2] == [k, k] || [low2, side2] == [0, 0]);
        if k == 0 || (k, prior) != (k2, prior2) || !whole {
            return false;
        }
        let f = f.first().copied().unwrap_or(1.0);
        pool_moment_words(out, newer, block, (k, side2 == 0, prior == 1), f);
        true
    }
}

/// [`Aggregate::pool_words`] of the words of two [`Moments`] over `k` columns
/// that keep a row count, a sum of squares and, where `prior` says so, the
/// prior's share: `newer` sums, and `block` sums or, where `row` says so, a
/// row alone.
pub(crate) fn pool_moment_words(
    out: &mut [f64],
    newer: &[f64],
    block: &[f64],
    (k, row, prior): (usize, bool, bool),
    f: f64,
) {
    let (w1, w2) = (newer[0], f * block[0]);
    if no_weight(w2) {
        out.copy_from_slice(newer);
        return;
    }
    let tri = row_at(k);
    let (m1, rest) = Means::of(&newer[1..], k, true);
    let (c1, own) = rest.split_at(tri);
    let (m2, rest) = Means::of(&block[1..], k, !row);
    let (c2, theirs) = rest.split_at(if row { 0 } else { tri });
    let (head, rest) = out.split_at_mut(1 + k);
    let (m_lo, rest) = rest.split_at_mut(k);
    let (c, tail) = rest.split_at_mut(tri);
    // The rows, the squares and the prior's share, which the older block's
    // first row has.
    tail[0] = f64::from_bits(own[0].to_bits() + theirs[0].to_bits());
    tail[1] = f * f * theirs[1] + own[1];
    if no_weight(w1) {
        head[0] = w2;
        head[1..].copy_from_slice(m2.hi);
        copy_or_zero(m_lo, m2.lo);
        if row {
            c.fill(0.0);
        } else {
            c.copy_from_slice(c2);
        }
        if prior {
            tail[2] = theirs[2];
        }
        return;
    }
    let w = w1 + w2;
    let (a, b) = (w1 / w, w2 / w);
    head[0] = w;
    if prior {
        tail[2] = b * theirs[2];
    }
    let mut take = |d: &mut [f64]| {
        let near = differences(d, m1, m2);
        pooled_means((&mut head[1..], m_lo), (m1, m2), d, a, b);
        if row {
            rank_one_out(c, c1, d, a, b);
        } else {
            pool_rows(c, c1, c2, d, a, b);
        }
        if near {
            for (i, &d) in d.iter().enumerate() {
                let ii = row_at(i) + i;
                let was = a * c1[ii] + b * c2.get(ii).copied().unwrap_or(0.0);
                c[ii] = pooled_variance(was, d, m1.hi[i], m2.hi[i], a, b);
            }
        }
    };
    if k <= 12 {
        take(&mut [0.0; 12][..k]);
    } else {
        crate::scratch::with_borrow_mut(&DIFF, |d| {
            d.resize(k, 0.0);
            take(d);
        });
    }
}

thread_local! {
    /// The difference of two sets' means, a pooling's working space.
    static DIFF: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// One learned row as a window's block.
#[derive(Clone, Copy)]
pub(crate) struct RowOf<'a> {
    pub(crate) x: &'a [f64],
    pub(crate) w: f64,
    pub(crate) prior: bool,
}

impl RowOf<'_> {
    /// [`Offer::write`] of the row as [`crate::DiagMoments`].
    pub(crate) fn write_diag(&self, out: &mut Packer) {
        // Its fields in their order, the variances left out.
        self.write_mean(out);
        out.dim(0);
        self.write_counts(out);
    }

    /// [`Offer::into_snapshot`] of the row as [`crate::DiagMoments`].
    pub(crate) fn diag(self) -> crate::DiagMoments {
        let m = self.into_snapshot();
        crate::DiagMoments {
            w: m.w,
            m: m.m,
            m_lo: m.m_lo,
            v: Vec::new(),
            rows: m.rows,
            q: m.q,
            ql: m.ql,
            prior: m.prior,
        }
    }

    fn write_mean(&self, out: &mut Packer) {
        self.w.pack(out);
        out.dim(self.x.len());
        if self.w > 0.0 {
            out.f64s(self.x);
        } else {
            // It teaches nothing, so its values are nowhere.
            self.x.iter().for_each(|_| out.f64(0.0));
        }
        // Its values are its means: no low parts.
        out.dim(0);
    }

    fn write_counts(&self, out: &mut Packer) {
        Some(u64::from(self.w > 0.0)).pack(out);
        Some(self.w * self.w).pack(out);
        None::<f64>.pack(out);
        self.prior.then_some(1.0).pack(out);
    }
}

impl Offer<Moments> for RowOf<'_> {
    fn bytes(&self) -> usize {
        entry_bytes(self.x.len(), self.prior)
    }

    fn write(&self, out: &mut Packer) {
        // `Moments`' fields in their order, the co-moments left out.
        self.write_mean(out);
        LowerTriangle::default().pack(out);
        self.write_counts(out);
    }

    fn into_snapshot(self) -> Moments {
        Moments {
            w: self.w,
            m: if self.w > 0.0 {
                self.x.to_vec()
            } else {
                vec![0.0; self.x.len()]
            },
            m_lo: Vec::new(),
            c: LowerTriangle::default(),
            rows: Some(u64::from(self.w > 0.0)),
            q: Some(self.w * self.w),
            ql: None,
            prior: self.prior.then_some(1.0),
        }
    }
}

/// An accumulator as the live sums of a window over its rows.
pub(crate) struct LiveCov<'a> {
    pub(crate) cov: &'a mut EwCov,
    pub(crate) x: &'a [f64],
    pub(crate) w: f64,
    pub(crate) lam: f64,
}

impl<'a> LiveCov<'a> {
    /// The live sums beside no row, for a read.
    pub(crate) fn read(cov: &'a mut EwCov) -> Self {
        Self {
            cov,
            x: &[],
            w: 0.0,
            lam: 1.0,
        }
    }
}

impl Live<Moments> for LiveCov<'_> {
    fn row(&self) -> impl Offer<Moments> + '_ {
        RowOf {
            x: self.x,
            w: self.w,
            prior: self.cov.precision_prior > 0.0,
        }
    }

    fn sums(&self) -> Moments {
        Moments::held(self.cov, self.lam)
    }

    fn sums_into(&self, out: &mut Moments) {
        out.set_held(self.cov, self.lam);
    }

    fn clear(&mut self) {
        self.cov.clear_rows();
    }
}

/// A window's moments, kept by a reader that reads them on every row and
/// written over there.
#[derive(Default)]
pub(crate) struct PooledView {
    cov: Option<EwCov>,
    closed: Closed<Moments>,
}

impl PooledView {
    /// The moments of the rows `snaps` and `live` hold: `live` itself where
    /// it holds them all.
    pub(crate) fn of<'a>(&'a mut self, snaps: &Stacks<Moments>, live: &'a EwCov) -> &'a EwCov {
        if self.form(snaps, live) {
            self.cov.as_ref().unwrap_or(live)
        } else {
            live
        }
    }

    /// Form the pooled moments, or answer that `live` holds every row.
    pub(crate) fn form(&mut self, snaps: &Stacks<Moments>, live: &EwCov) -> bool {
        let Some((f, older)) = snaps.closed(&mut self.closed) else {
            return false;
        };
        if no_weight(f[0] * older.w) {
            return false;
        }
        self.cov
            .get_or_insert_with(|| live.clone())
            .set_pooled(live, older, f[0]);
        if let (Some(cov), Some((f, bounds))) = (self.cov.as_mut(), snaps.rounding()) {
            cov.judge(bounds, f);
        }
        true
    }

    /// The moments [`Self::form`] formed.
    pub(crate) fn into_cov(self) -> Option<EwCov> {
        self.cov
    }
}

/// The weight, the sum of squared weights and the count of the rows a window
/// holds, as [`PooledView::of`]'s moments have them, without forming those;
/// `None` where `live` holds every row.
#[inline(never)]
pub(crate) fn window_weights(
    snaps: &Stacks<Moments>,
    live: &EwCov,
) -> Option<(f64, Option<f64>, u64)> {
    let part = |s: &Moments| (s.w, s.q, s.rows.unwrap_or(0));
    let pooled = |(w1, q1, r1): (f64, Option<f64>, u64), f: f64, (w2, q2, r2)| {
        (w2 + f * w1, pooled_square(q1, f, q2), r1 + r2)
    };
    let (f, older) = match snaps.parts() {
        (None, None) => return None,
        (Some((s, f)), None) | (None, Some((s, f))) => (f[0], part(s)),
        (Some((front, f)), Some((run, to_now))) if f[0] * front.w > 0.0 => {
            (to_now[0], pooled(part(front), f[0], part(run)))
        }
        (Some(_), Some((run, to_now))) => (to_now[0], part(run)),
    };
    if no_weight(f * older.0) {
        return None;
    }
    Some(pooled(
        older,
        f,
        (live.w_sum, live.q_sum(), live.rows_learned),
    ))
}

impl EwCov {
    /// The means, each a pair.
    pub(crate) fn pairs(&self) -> Means<'_> {
        Means {
            hi: &self.m,
            lo: &self.m_lo,
        }
    }

    /// Hold no row, as a new accumulator does, keeping what is configured:
    /// a window whose rows have all gone to sums it keeps apart, or left.
    pub(crate) fn clear_rows(&mut self) {
        self.pending.clear_rows();
        self.w_sum = 0.0;
        self.q_sum = crate::sqsum::KishSum::of(Some(0.0));
        self.q_lo = None;
        self.precision_scale = 1.0;
        self.rows_learned = 0;
        self.m.fill(0.0);
        self.m_lo.fill(0.0);
        self.c.packed_mut().fill(0.0);
        self.merged.forget();
        self.runs = Runs::off();
    }

    /// `self` as the moments of `live`'s rows and of the rows of `older`,
    /// which came before them and whose weights have decayed by `f`,
    /// written over what `self` holds.
    pub(crate) fn set_pooled(&mut self, live: &EwCov, older: &Moments, f: f64) {
        debug_assert!(!live.has_pending(), "a window's sums are read flushed");
        let k = live.k;
        if !self.has_shape(k) || self.c.packed().len() != row_at(k) {
            *self = live.clone();
        }
        if no_weight(f * older.w) {
            return self.set_live(live);
        }
        let (w1, w2) = (f * older.w, live.w_sum);
        let w = w1 + w2;
        let (a, b) = (w1 / w, w2 / w);
        let mut dev = std::mem::take(&mut self.dev.0);
        dev.resize(k, 0.0);
        let (m1, m2) = (older.pairs(), live.pairs());
        let resolved = differences(&mut dev, m1, m2);
        pooled_means((&mut self.m, &mut self.m_lo), (m1, m2), &dev, a, b);
        let (c1, c2) = (older.c.packed(), live.c.packed());
        pool_rows(self.c.packed_mut(), c1, c2, &dev, a, b);
        if resolved {
            for (i, &d) in dev.iter().enumerate() {
                let ii = row_at(i) + i;
                self.c.packed_mut()[ii] =
                    pooled_variance(a * c1[ii] + b * c2[ii], d, older.m[i], live.m[i], a, b);
            }
        }
        self.dev.0 = dev;
        let rows = live.rows_learned + older.rows.unwrap_or(0);
        self.w_sum = w;
        self.q_sum = crate::sqsum::KishSum::of(pooled_square(older.q, f, live.q_sum()));
        self.q_lo = None;
        self.rows_learned = rows;
        self.prior_scale = live.prior_scale;
        self.precision_prior = live.precision_prior;
        // The first row's share of the weight ([`Self::precision_scale`]):
        // the older rows' first is the window's.
        self.precision_scale = a * older.prior.unwrap_or(1.0);
        self.threads = live.threads;
        self.merged.forget();
        self.runs = Runs::off();
        self.pending.clear_rows();
        self.pending.block_rows = live.pending.block_rows;
    }

    /// Read each variance that is inside the rounding a state's sums brought
    /// ([`crate::window::since`]), `bounds` brought to now by `f`, as no
    /// spread, and its co-moments with it.
    #[cold]
    pub(crate) fn judge(&mut self, bounds: &[f64], f: f64) {
        for (i, &bound) in bounds.iter().enumerate().take(self.k) {
            if crate::window::inside(self.var(i), self.w_sum, f * bound) {
                crate::window::no_spread(self.c.packed_mut(), self.k, i);
            }
        }
    }

    /// The row just learned at weight `w` is the first of these rows by its
    /// own time, though learned after others: the precision prior is read at
    /// its weight ([`Self::precision_scale`]).
    pub(crate) fn begin_with(&mut self, w: f64) {
        if w > 0.0 {
            self.precision_scale = w / self.w_sum;
        }
    }

    /// `self`, of `live`'s shape, as `live`'s moments, written over what
    /// `self` holds: a window's where its older rows hold no weight.
    fn set_live(&mut self, live: &EwCov) {
        self.m.copy_from_slice(&live.m);
        self.m_lo.copy_from_slice(&live.m_lo);
        self.c.copy_from_packed(live.c.packed());
        self.w_sum = live.w_sum;
        self.q_sum = live.q_sum;
        self.q_lo = None;
        self.rows_learned = live.rows_learned;
        self.prior_scale = live.prior_scale;
        self.precision_prior = live.precision_prior;
        self.precision_scale = live.precision_scale;
        self.threads = live.threads;
        self.merged.forget();
        self.runs = Runs::off();
        self.pending.clear_rows();
        self.pending.block_rows = live.pending.block_rows;
    }
}

#[cfg(test)]
mod tests;

impl TargetMoments {
    /// The moments of no row of `t` targets, as an entry of a window holds
    /// them: a mean of one double, no low parts.
    pub(crate) fn none(t: usize) -> Self {
        Self {
            mean_lo: Vec::new(),
            ..Self::new(t)
        }
    }

    /// These decayed by `lam`, as an entry of a window whose sums they are.
    pub(crate) fn held_into(&self, lam: f64, out: &mut Self) {
        let Self {
            mean,
            var,
            q,
            mean_lo,
            q_scale,
            q_lo,
        } = out;
        set(mean, &self.mean);
        set(var, &self.var);
        q.clear();
        q.extend((0..self.q.len()).map(|j| self.q_value(j) * lam * lam));
        mean_lo.clear();
        q_scale.clear();
        q_lo.clear();
    }

    /// Whether these are an entry of a window over `t` targets.
    pub(crate) fn fits(&self, t: usize) -> bool {
        self.mean.len() == t
            && self.var.len() == t
            && self.q.len() == t
            && self.q.iter().all(|q| q.is_finite() && *q >= 0.0)
            && self.mean_lo.is_empty()
            && self.q_scale.is_empty()
            && self.q_lo.is_empty()
    }

    /// Target `j`'s moments with those of another set of its rows: their
    /// mean and variance, and their squares as the pooled sum has them.
    /// `shares` are the two sets' and `dy` the [`difference`] of their means,
    /// `None` where these hold no row. The pooled mean is the one the
    /// cross-moments beside these keep as a pair, [`Self::set_mean`]'s.
    pub(crate) fn pool(
        &mut self,
        j: usize,
        (y2, v2, q2): (f64, f64, f64),
        shares: Option<(f64, f64, f64)>,
    ) {
        let Some((a, b, dy)) = shares else {
            (self.var[j], self.q[j]) = (v2, q2 + self.q[j]);
            return;
        };
        let was = a * self.var[j] + b * v2;
        self.var[j] = pooled_variance(was, dy, self.mean[j], y2, a, b);
        self.q[j] += q2;
    }

    /// Target `j`'s mean, as one double.
    pub(crate) fn set_mean(&mut self, j: usize, mean: f64) {
        self.mean[j] = mean;
    }

    /// Hold no row.
    pub(crate) fn clear_rows(&mut self) {
        let Self {
            mean,
            var,
            q,
            mean_lo,
            q_scale,
            q_lo,
        } = self;
        for v in [mean, var, q, mean_lo] {
            v.fill(0.0);
        }
        q_scale.clear();
        q_lo.clear();
    }

    /// Target `j`'s moments as `other` has them, the squares as one double.
    pub(crate) fn set_from(&mut self, j: usize, other: &Self) {
        let mean = (other.mean[j], other.mean_lo[j]);
        self.set(j, mean, other.var[j], other.q_value(j));
    }

    /// Target `j`'s mean, variance and sum of squared weights.
    pub(crate) fn set(&mut self, j: usize, (mean, lo): (f64, f64), var: f64, q: f64) {
        (self.mean[j], self.mean_lo[j]) = (mean, lo);
        (self.var[j], self.q[j]) = (var, q);
        self.q_scale.clear();
        self.q_lo.clear();
    }

    /// A target of weight 0 in `wj` has no mean and no variance: NaN.
    pub(crate) fn none_without_rows(&mut self, wj: &[f64]) {
        self.fill_without_rows(wj, f64::NAN);
    }

    /// A target of weight 0 in `wj` as an entry of a window has it, 0.
    pub(crate) fn zero_without_rows(&mut self, wj: &[f64]) {
        self.fill_without_rows(wj, 0.0);
        self.mean_lo = Vec::new();
    }

    fn fill_without_rows(&mut self, wj: &[f64], v: f64) {
        for (j, _) in wj.iter().enumerate().filter(|(_, w)| no_weight(**w)) {
            (self.mean[j], self.var[j]) = (v, v);
        }
    }
}
