//! `marginal`'s hard window ([`crate::Stacks`]): the sums a window keeps of
//! its rows, how two sets of them are pooled, and how a pair is read from
//! them. Each target has a weight of its own, so each target's pairs are
//! pooled with its own shares: with `W1` and `W2` target `t`'s weights in two
//! sets of rows, `a = W1/W`, `b = W2/W` and `d` the difference of two means,
//!
//! ```text
//! m = m1 + b d,   C = a C1 + b C2 + a b d d'
//! ```
//!
//! for the two variances and the covariance of a pair, every mean a pair of
//! doubles ([`crate::ewcov`]'s `pool` module has the account). A lagged moment is a plain mean over the
//! target's rows about a fixed origin ([`crate::LagOrigin`]), so it pools as
//! `a C1 + b C2`.

use super::*;
use crate::ewcov::pool::{
    Means, copy_or_zero, difference, no_weight, pooled_mean, pooled_variance, stepped,
};
use crate::window::{Aggregate, Live, Offer, Pack, Packer, floats};

/// The window's clock and the sums of its rows that the model's own do not
/// hold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Windowed {
    pub(super) clock: f64,
    pub(super) snaps: crate::Stacks<MarginalMoments>,
}

/// Every accumulator a pair is read from, over some of a window's rows; or,
/// in a state saved before the window's sums were its own, over every row
/// before a snapshot, until [`Marginal::convert_window`] has made it the
/// former.
///
/// A row alone is held short ([`Self::is_row`]): its features once in `mx`,
/// each target's weight in `wt`, 0 where it is absent, and its value in `my`,
/// with no co-moment, no squared weight and no count, all of which follow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct MarginalMoments {
    pub(super) w_sum: f64,
    pub(super) wt: Vec<f64>,
    pub(super) qt: Vec<f64>,
    pub(super) my: Vec<f64>,
    pub(super) syy: Vec<f64>,
    pub(super) mx: Vec<f64>,
    pub(super) sxx: Vec<f64>,
    pub(super) sxy: Vec<f64>,
    /// Each target's count of learned rows; `None` in a row alone.
    #[serde(default)]
    pub(super) rows: Option<Vec<u64>>,
    /// The lag moments, under a `window` with `lags` (docs/PLAN.md task 137):
    /// `6L·T + 3(L + C)·p·T` doubles beside the `(3p + 5)·T` above, `C` the
    /// cross lags.
    #[serde(default)]
    pub(super) lag: Option<crate::LagMoments>,
    /// Each `Q_t`'s low part, which only a snapshot of a state saved before
    /// the window's sums were its own holds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) qt_lo: Vec<f64>,
    /// What each mean of a target leaves out ([`crate::comp`]), and each of a
    /// feature. Empty, and not written, in a row alone, whose values are its
    /// means, and in a snapshot of such a state.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) my_lo: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) mx_lo: Vec<f64>,
}

crate::pack_fields!(MarginalMoments {
    w_sum,
    wt,
    qt,
    my,
    my_lo,
    syy,
    mx,
    mx_lo,
    sxx,
    sxy,
    rows,
    lag,
    qt_lo
});

impl MarginalMoments {
    /// Whether this is a row alone.
    fn is_row(&self) -> bool {
        self.rows.is_none()
    }

    /// Sums over `p` features and `t` targets of no row.
    fn none(p: usize, t: usize, lag: Option<crate::LagMoments>) -> Self {
        let (per, pairs) = (vec![0.0; t], vec![0.0; p * t]);
        Self {
            w_sum: 0.0,
            wt: per.clone(),
            qt: per.clone(),
            my: per.clone(),
            syy: per.clone(),
            my_lo: per,
            mx_lo: pairs.clone(),
            mx: pairs.clone(),
            sxx: pairs.clone(),
            sxy: pairs,
            rows: Some(vec![0; t]),
            lag,
            qt_lo: Vec::new(),
        }
    }

    /// Whether this is an entry of a window over `p` features and `t`
    /// targets, a row alone only where `row` says one may stand.
    pub(super) fn fits(
        &self,
        (p, t): (usize, usize),
        row: bool,
        lag: Option<&crate::MarginalLags>,
    ) -> bool {
        let alone = row && self.is_row();
        let (per, pairs) = if alone { (0, 0) } else { (t, p * t) };
        self.wt.len() == t
            && self.my.len() == t
            && self.qt.len() == per
            && self.syy.len() == per
            && self.my_lo.len() == per
            && self.mx_lo.len() == pairs
            && self.mx.len() == if alone { p } else { pairs }
            && self.sxx.len() == pairs
            && self.sxy.len() == pairs
            && self.qt_lo.is_empty()
            && (alone || self.rows.as_ref().is_some_and(|r| r.len() == t))
            && self
                .wt
                .iter()
                .chain([&self.w_sum])
                .all(|w| w.is_finite() && *w >= 0.0)
            && match (&self.lag, lag) {
                (Some(l), Some(of)) => l.matches(of) && l.matching(),
                (None, None) => true,
                _ => false,
            }
    }

    fn view(&self) -> View<'_> {
        View {
            wt: &self.wt,
            my: Means {
                hi: &self.my,
                lo: &self.my_lo,
            },
            syy: &self.syy,
            mx: Means {
                hi: &self.mx,
                lo: &self.mx_lo,
            },
            sxx: &self.sxx,
            sxy: &self.sxy,
        }
    }
}

impl crate::Footprint for MarginalMoments {
    /// Every vector the sums hold, the per-target row counts included
    /// (docs/PLAN.md task 130). A row alone is counted as the sums it
    /// becomes.
    fn footprint(&self) -> usize {
        let lag = self.lag.as_ref().map_or(0, crate::Footprint::footprint);
        if self.is_row() {
            return entry_bytes(self.mx.len(), self.wt.len(), lag);
        }
        std::mem::size_of::<f64>()
            + [
                &self.wt,
                &self.qt,
                &self.my,
                &self.my_lo,
                &self.syy,
                &self.mx,
                &self.mx_lo,
                &self.sxx,
                &self.sxy,
            ]
            .iter()
            .map(|v| floats(v))
            .sum::<usize>()
            + self
                .rows
                .as_ref()
                .map_or(0, |r| std::mem::size_of_val(r.as_slice()))
            + lag
            + floats(&self.qt_lo)
    }
}

/// The bytes a budget counts of one entry of a window over `p` features and
/// `t` targets, `lag` of them the lag moments': the weight of every row, and
/// per target a weight, its squares, a mean and what it leaves out, a
/// variance, a count of rows and four numbers a feature.
fn entry_bytes(p: usize, t: usize, lag: usize) -> usize {
    (1 + (6 + 4 * p) * t) * std::mem::size_of::<f64>() + lag
}

/// The numbers a pooling reads of one set of rows; `syy`, `sxx` and `sxy`
/// empty in a row alone, whose `mx` holds each feature once.
#[derive(Clone, Copy)]
struct View<'a> {
    wt: &'a [f64],
    my: Means<'a>,
    syy: &'a [f64],
    mx: Means<'a>,
    sxx: &'a [f64],
    sxy: &'a [f64],
}

/// Where a pooling writes, laid out as [`View`].
struct Out<'a> {
    wt: &'a mut [f64],
    my: &'a mut [f64],
    my_lo: &'a mut [f64],
    syy: &'a mut [f64],
    mx: &'a mut [f64],
    mx_lo: &'a mut [f64],
    sxx: &'a mut [f64],
    sxy: &'a mut [f64],
}

/// The share of target `t`'s pooled weight that is the newer rows', and the
/// older's, whose weights are first scaled by `f`.
#[inline]
fn shares(newer: f64, older: f64, f: f64) -> (f64, f64) {
    let (w1, w2) = (newer, f * older);
    if no_weight(w2) {
        (1.0, 0.0)
    } else if no_weight(w1) {
        (0.0, 1.0)
    } else {
        let w = w1 + w2;
        (w1 / w, w2 / w)
    }
}

/// `newer`'s sums with those of the older `block`, whose weights are scaled
/// by `f`, written to `out`.
fn pool(out: &mut Out<'_>, newer: View<'_>, block: View<'_>, f: f64) {
    let n = newer.wt.len();
    let p = newer.mx.hi.len() / n.max(1);
    let row = block.sxx.is_empty();
    for t in 0..n {
        let r = t * p..(t + 1) * p;
        let (w1, w2) = (newer.wt[t], f * block.wt[t]);
        let (m, m_lo, sx, sc) = (
            &mut out.mx[r.clone()],
            &mut out.mx_lo[r.clone()],
            &mut out.sxx[r.clone()],
            &mut out.sxy[r.clone()],
        );
        if no_weight(w2) {
            (out.wt[t], out.syy[t]) = (w1, newer.syy[t]);
            (out.my[t], out.my_lo[t]) = newer.my.get(t);
            m.copy_from_slice(&newer.mx.hi[r.clone()]);
            m_lo.copy_from_slice(&newer.mx.lo[r.clone()]);
            sx.copy_from_slice(&newer.sxx[r.clone()]);
            sc.copy_from_slice(&newer.sxy[r]);
            continue;
        }
        let m2 = if row {
            block.mx
        } else {
            block.mx.part(r.clone())
        };
        if no_weight(w1) {
            out.wt[t] = w2;
            (out.my[t], out.my_lo[t]) = block.my.get(t);
            m.copy_from_slice(m2.hi);
            copy_or_zero(m_lo, m2.lo);
            if row {
                out.syy[t] = 0.0;
                sx.fill(0.0);
                sc.fill(0.0);
            } else {
                out.syy[t] = block.syy[t];
                sx.copy_from_slice(&block.sxx[r.clone()]);
                sc.copy_from_slice(&block.sxy[r]);
            }
            continue;
        }
        let w = w1 + w2;
        let (a, b) = (w1 / w, w2 / w);
        let (my1, my2) = (newer.my.get(t), block.my.get(t));
        let dy = difference(my1, my2);
        let syy2 = if row { 0.0 } else { block.syy[t] };
        out.wt[t] = w;
        out.syy[t] = pooled_variance(a * newer.syy[t] + b * syy2, dy, my1.0, my2.0, a, b);
        (out.my[t], out.my_lo[t]) = pooled_mean(my1, my2, dy, a, b);
        let m1 = newer.mx.part(r.clone());
        let own = [&newer.sxx[r.clone()], &newer.sxy[r.clone()]];
        let mix = (a, b, a * b * dy);
        if row {
            pool_pairs(mix, (m1, m2), own, None, (m, m_lo), sx, sc);
        } else {
            let theirs = (&block.sxx[r.clone()], &block.sxy[r]);
            pool_pairs(mix, (m1, m2), own, Some(theirs), (m, m_lo), sx, sc);
        }
    }
}

/// One target's pairs of [`pool`]: `m1` and `own` the newer rows' means,
/// variances and covariances, `m2` and `theirs` the block's, a row's having
/// means alone, with no low parts.
#[inline(always)]
fn pool_pairs(
    (a, b, ab_dy): (f64, f64, f64),
    (m1, m2): (Means<'_>, Means<'_>),
    [s1, c1]: [&[f64]; 2],
    theirs: Option<(&[f64], &[f64])>,
    (m, m_lo): (&mut [f64], &mut [f64]),
    sx: &mut [f64],
    sc: &mut [f64],
) {
    let p = m.len();
    let (hi1, lo1, hi2) = (&m1.hi[..p], &m1.lo[..p], &m2.hi[..p]);
    let (s1, c1) = (&s1[..p], &c1[..p]);
    let (sx, sc) = (&mut sx[..p], &mut sc[..p]);
    let ab = a * b;
    let mut near = false;
    match theirs {
        None => {
            for j in 0..p {
                let d = difference((hi1[j], lo1[j]), (hi2[j], 0.0));
                near |= (d != 0.0) & (d.abs() <= crate::comp::threshold(hi2[j], hi1[j]));
                sx[j] = a * s1[j] + ab * d * d;
                sc[j] = a * c1[j] + ab_dy * d;
                // Kept here until the means are formed.
                m[j] = d;
            }
        }
        Some((s2, c2)) => {
            let (s2, c2, lo2) = (&s2[..p], &c2[..p], &m2.lo[..p]);
            for j in 0..p {
                let d = difference((hi1[j], lo1[j]), (hi2[j], lo2[j]));
                near |= (d != 0.0) & (d.abs() <= crate::comp::threshold(hi2[j], hi1[j]));
                sx[j] = (a * s1[j] + b * s2[j]) + ab * d * d;
                sc[j] = (a * c1[j] + b * c2[j]) + ab_dy * d;
                m[j] = d;
            }
        }
    }
    if near {
        for j in 0..p {
            let was = match theirs {
                None => a * s1[j],
                Some((s2, _)) => a * s1[j] + b * s2[j],
            };
            sx[j] = pooled_variance(was, m[j], hi1[j], hi2[j], a, b);
        }
    }
    means_from_differences(m, m_lo, (m1, m2), a, b);
}

/// [`crate::ewcov::pool::pooled_means`], the differences of the means read
/// from where the means go.
#[inline(always)]
fn means_from_differences(
    m: &mut [f64],
    m_lo: &mut [f64],
    (m1, m2): (Means<'_>, Means<'_>),
    a: f64,
    b: f64,
) {
    let p = m.len();
    let m_lo = &mut m_lo[..p];
    let mut step = |from: &[f64], low: Option<&[f64]>, share: f64| {
        let from = &from[..p];
        match low {
            None => {
                for j in 0..p {
                    (m[j], m_lo[j]) = stepped(from[j], share * m[j] + 0.0);
                }
            }
            Some(low) => {
                let low = &low[..p];
                for j in 0..p {
                    (m[j], m_lo[j]) = stepped(from[j], share * m[j] + low[j]);
                }
            }
        }
    };
    if a >= b {
        step(m1.hi, Some(m1.lo), b);
    } else {
        step(m2.hi, (!m2.lo.is_empty()).then_some(m2.lo), -a);
    }
}

/// The squares and the count of a row's weight `w`.
#[inline]
fn of_row(w: f64) -> (f64, u64) {
    (w * w, u64::from(w > 0.0))
}

impl Aggregate for MarginalMoments {
    fn pool_in(&mut self, other: &Self, f: &[f64], _older: bool) {
        if self.is_row() {
            // A row other rows join becomes sums.
            let mut sums = self.emptied();
            sums.pool_in(self, &[1.0], true);
            *self = sums;
        }
        self.clone().pool_into(other, f, self);
    }

    fn pool_into(&self, other: &Self, f: &[f64], out: &mut Self) {
        let f = f.first().copied().unwrap_or(1.0);
        let t = self.wt.len();
        for (o, own) in [
            (&mut out.wt, &self.wt),
            (&mut out.my, &self.my),
            (&mut out.my_lo, &self.my_lo),
            (&mut out.syy, &self.syy),
            (&mut out.mx, &self.mx),
            (&mut out.mx_lo, &self.mx_lo),
            (&mut out.sxx, &self.sxx),
            (&mut out.sxy, &self.sxy),
        ] {
            o.resize(own.len(), 0.0);
        }
        out.w_sum = self.w_sum + f * other.w_sum;
        pool(
            &mut Out {
                wt: &mut out.wt,
                my: &mut out.my,
                my_lo: &mut out.my_lo,
                syy: &mut out.syy,
                mx: &mut out.mx,
                mx_lo: &mut out.mx_lo,
                sxx: &mut out.sxx,
                sxy: &mut out.sxy,
            },
            self.view(),
            other.view(),
            f,
        );
        out.qt.clone_from(&self.qt);
        out.rows.clone_from(&self.rows);
        out.qt_lo.clear();
        for i in 0..t {
            if no_weight(f * other.wt[i]) {
                continue;
            }
            let (q, n) = match &other.rows {
                Some(rows) => (other.qt[i], rows[i]),
                None => of_row(other.wt[i]),
            };
            out.qt[i] = f * f * q + self.qt[i];
            if let Some(rows) = out.rows.as_mut() {
                rows[i] += n;
            }
        }
        out.lag.clone_from(&self.lag);
        if let (Some(lag), Some(theirs)) = (out.lag.as_mut(), other.lag.as_ref()) {
            let mix: Vec<_> = (0..t).map(|i| shares(self.wt[i], other.wt[i], f)).collect();
            lag.pool_in(theirs, &mix);
        }
    }

    fn emptied(&self) -> Self {
        let t = self.wt.len();
        let p = if self.is_row() {
            self.mx.len()
        } else {
            self.mx.len() / t.max(1)
        };
        Self::none(p, t, self.lag.as_ref().map(crate::LagMoments::emptied))
    }

    fn pool_words(
        out: &mut [f64],
        (newer, of): (&[f64], &[usize]),
        (block, its): (&[f64], &[usize]),
        f: &[f64],
    ) -> bool {
        // The dimensions `MarginalMoments` writes: the nine vectors', then
        // whether the counts are there and how many, then the lag moments'.
        let [t, _, _, _, _, _, _, _, pt, 1, _, lags @ ..] = of else {
            return false;
        };
        let (t, pt) = (*t, *pt);
        if t == 0 || of[..11] != [t, t, t, t, t, pt, pt, pt, pt, 1, t] {
            return false;
        }
        let p = pt / t;
        let (row, its_lags) = match its {
            [t2, 0, t3, 0, 0, p2, 0, 0, 0, 0, lags @ ..] if (*t2, *t3, *p2) == (t, t, p) => {
                (true, lags)
            }
            whole if whole.len() >= 11 && whole[..11] == of[..11] => (false, &whole[11..]),
            _ => return false,
        };
        if lags != its_lags {
            return false;
        }
        let f = f.first().copied().unwrap_or(1.0);
        // `w_sum`, `wt`, `qt`, `my`, `my_lo`, `syy`, `mx`, `mx_lo`, `sxx`,
        // `sxy`, `rows`.
        let sums = 1 + 6 * t + 4 * pt;
        let own = Laid::of(&newer[..sums], t, pt);
        let (theirs, taken) = if row {
            let wt = &block[1..1 + t];
            let my = &block[1 + t..1 + 2 * t];
            let mx = &block[1 + 2 * t..1 + 2 * t + p];
            let none = &block[..0];
            let view = View {
                wt,
                my: Means { hi: my, lo: none },
                syy: none,
                mx: Means { hi: mx, lo: none },
                sxx: none,
                sxy: none,
            };
            (view, 1 + 2 * t + p)
        } else {
            (Laid::of(&block[..sums], t, pt).view, sums)
        };
        let (o, o_lag) = out.split_at_mut(sums);
        o[0] = newer[0] + f * block[0];
        let (wt, rest) = o[1..].split_at_mut(t);
        let (qt, rest) = rest.split_at_mut(t);
        let (my, rest) = rest.split_at_mut(t);
        let (my_lo, rest) = rest.split_at_mut(t);
        let (syy, rest) = rest.split_at_mut(t);
        let (mx, rest) = rest.split_at_mut(pt);
        let (mx_lo, rest) = rest.split_at_mut(pt);
        let (sxx, rest) = rest.split_at_mut(pt);
        let (sxy, rows) = rest.split_at_mut(pt);
        pool(
            &mut Out {
                wt,
                my,
                my_lo,
                syy,
                mx,
                mx_lo,
                sxx,
                sxy,
            },
            own.view,
            theirs,
            f,
        );
        let counts = (!row).then(|| Laid::of(&block[..sums], t, pt));
        for i in 0..t {
            (qt[i], rows[i]) = (own.qt[i], own.rows[i]);
            if no_weight(f * theirs.wt[i]) {
                continue;
            }
            let (q, n) = match &counts {
                Some(c) => (c.qt[i], c.rows[i].to_bits()),
                None => of_row(theirs.wt[i]),
            };
            qt[i] = f * f * q + own.qt[i];
            rows[i] = f64::from_bits(own.rows[i].to_bits() + n);
        }
        // A lag's flag, then its dimensions, then `qt_lo`'s, which is 0.
        match lags {
            [0, 0] => true,
            [1, dims @ .., 0] => crate::LagMoments::pool_words(
                o_lag,
                &newer[sums..],
                &block[taken..],
                (p, t),
                dims,
                |i| shares(own.view.wt[i], theirs.wt[i], f),
            ),
            _ => false,
        }
    }
}

/// The words of sums that are not a row's, laid out.
struct Laid<'a> {
    view: View<'a>,
    qt: &'a [f64],
    rows: &'a [f64],
}

impl<'a> Laid<'a> {
    fn of(words: &'a [f64], t: usize, pt: usize) -> Self {
        let (wt, rest) = words[1..].split_at(t);
        let (qt, rest) = rest.split_at(t);
        let (my, rest) = Means::of(rest, t, true);
        let (syy, rest) = rest.split_at(t);
        let (mx, rest) = Means::of(rest, pt, true);
        let (sxx, rest) = rest.split_at(pt);
        let (sxy, rows) = rest.split_at(pt);
        Self {
            view: View {
                wt,
                my,
                syy,
                mx,
                sxx,
                sxy,
            },
            qt,
            rows,
        }
    }
}

/// A learned row, and the model's sums it is about to join.
pub(super) struct LiveOf<'a> {
    pub(super) x: &'a [f64],
    pub(super) y: &'a [Option<f64>],
    pub(super) w: f64,
    pub(super) lam: f64,
    pub(super) w_sum: &'a mut f64,
    /// `wt`, `qt`, `my`, `syy`, `mx`, `sxx`, `sxy`, `mx_lo` and `my_lo`.
    pub(super) sums: [&'a mut Vec<f64>; 9],
    pub(super) rows: &'a mut Vec<u64>,
    pub(super) lag: Option<&'a mut crate::MarginalLags>,
}

impl Live<MarginalMoments> for LiveOf<'_> {
    fn row(&self) -> impl Offer<MarginalMoments> + '_ {
        RowOf {
            x: self.x,
            y: self.y,
            w: self.w,
            lag: self.lag.as_deref(),
        }
    }

    fn sums(&self) -> MarginalMoments {
        let mut out = MarginalMoments::none(0, 0, None);
        self.sums_into(&mut out);
        out
    }

    fn sums_into(&self, out: &mut MarginalMoments) {
        let [wt, qt, my, syy, mx, sxx, sxy, mx_lo, my_lo] = &self.sums;
        let lam = self.lam;
        out.w_sum = *self.w_sum * lam;
        let scaled = |out: &mut Vec<f64>, v: &[f64], by: &dyn Fn(f64) -> f64| {
            out.clear();
            out.extend(v.iter().map(|&v| by(v)));
        };
        scaled(&mut out.wt, wt, &|w| w * lam);
        scaled(&mut out.qt, qt, &|q| q * lam * lam);
        for (out, v) in [
            (&mut out.my, my),
            (&mut out.my_lo, my_lo),
            (&mut out.syy, syy),
            (&mut out.mx, mx),
            (&mut out.mx_lo, mx_lo),
            (&mut out.sxx, sxx),
            (&mut out.sxy, sxy),
        ] {
            out.clone_from(*v);
        }
        out.rows.get_or_insert_default().clone_from(self.rows);
        out.lag = self.lag.as_ref().map(|l| l.moments());
        out.qt_lo.clear();
    }

    fn clear(&mut self) {
        *self.w_sum = 0.0;
        for v in &mut self.sums {
            v.fill(0.0);
        }
        self.rows.fill(0);
        if let Some(lag) = self.lag.as_mut() {
            lag.clear_sums();
        }
    }
}

/// One learned row as a window's block.
#[derive(Clone, Copy)]
struct RowOf<'a> {
    x: &'a [f64],
    y: &'a [Option<f64>],
    w: f64,
    lag: Option<&'a crate::MarginalLags>,
}

impl RowOf<'_> {
    fn weight(&self, y: Option<f64>) -> f64 {
        if y.is_some() { self.w } else { 0.0 }
    }

    /// A target's value: 0, as each feature's, where the row teaches nothing.
    fn value(&self, y: Option<f64>) -> f64 {
        y.filter(|_| self.w > 0.0).unwrap_or(0.0)
    }
}

impl Offer<MarginalMoments> for RowOf<'_> {
    fn bytes(&self) -> usize {
        let lag = self.lag.map_or(0, crate::MarginalLags::moments_bytes);
        entry_bytes(self.x.len(), self.y.len(), lag)
    }

    fn write(&self, out: &mut Packer) {
        // `MarginalMoments`' fields in their order.
        self.w.pack(out);
        out.dim(self.y.len());
        for &y in self.y {
            out.f64(self.weight(y));
        }
        out.dim(0);
        out.dim(self.y.len());
        for &y in self.y {
            out.f64(self.value(y));
        }
        // No low parts: its values are its means.
        out.dim(0);
        out.dim(0);
        out.dim(self.x.len());
        if self.w > 0.0 {
            out.f64s(self.x);
        } else {
            self.x.iter().for_each(|_| out.f64(0.0));
        }
        (0..3).for_each(|_| out.dim(0));
        None::<Vec<u64>>.pack(out);
        self.lag.map(|l| l.row_moments(self.x, self.y)).pack(out);
        out.dim(0);
    }

    fn into_snapshot(self) -> MarginalMoments {
        MarginalMoments {
            w_sum: self.w,
            wt: self.y.iter().map(|&y| self.weight(y)).collect(),
            qt: Vec::new(),
            my: self.y.iter().map(|&y| self.value(y)).collect(),
            syy: Vec::new(),
            mx: if self.w > 0.0 {
                self.x.to_vec()
            } else {
                vec![0.0; self.x.len()]
            },
            sxx: Vec::new(),
            sxy: Vec::new(),
            rows: None,
            lag: self.lag.map(|l| l.row_moments(self.x, self.y)),
            qt_lo: Vec::new(),
            my_lo: Vec::new(),
            mx_lo: Vec::new(),
        }
    }
}

/// The moments one pair is read from.
#[derive(Debug, Clone, Copy)]
pub(super) struct PairSums {
    pub(super) w: f64,
    pub(super) q: f64,
    pub(super) rows: u64,
    pub(super) mx: (f64, f64),
    pub(super) my: (f64, f64),
    pub(super) sxx: f64,
    pub(super) syy: f64,
    pub(super) sxy: f64,
}

impl PairSums {
    /// `self` with the rows of `older` too, whose weights are scaled by `f`.
    fn with(self, older: &Self, f: f64) -> Self {
        let (w1, w2) = (f * older.w, self.w);
        if no_weight(w1) {
            return self;
        }
        let rows = older.rows + self.rows;
        let q = f * f * older.q + self.q;
        if no_weight(w2) {
            return Self {
                w: w1,
                q,
                rows,
                ..*older
            };
        }
        let w = w1 + w2;
        let (a, b) = (w1 / w, w2 / w);
        let dx = difference(older.mx, self.mx);
        let dy = difference(older.my, self.my);
        Self {
            w,
            q,
            rows,
            mx: pooled_mean(older.mx, self.mx, dx, a, b),
            my: pooled_mean(older.my, self.my, dy, a, b),
            sxx: pooled_variance(
                a * older.sxx + b * self.sxx,
                dx,
                older.mx.0,
                self.mx.0,
                a,
                b,
            ),
            syy: pooled_variance(
                a * older.syy + b * self.syy,
                dy,
                older.my.0,
                self.my.0,
                a,
                b,
            ),
            sxy: (a * older.sxy + b * self.sxy) + a * b * dy * dx,
        }
    }
}

/// The parts of a window that the model's own sums do not hold, each with
/// the factor that brings its weights to the last learned row.
#[derive(Clone, Copy)]
pub(super) struct Older<'a>(pub(super) [Option<(&'a MarginalMoments, f64)>; 2]);

impl<'a> Older<'a> {
    pub(super) fn of(snaps: &'a crate::Stacks<MarginalMoments>) -> Self {
        let (front, run) = snaps.parts();
        // The front's factor is to the closed blocks' row where there are
        // any, whose own is to the last learned row's.
        let to_run = run.map_or(1.0, |(_, f)| f[0]);
        Self([
            front.map(|(s, f)| (s, f[0] * to_run)),
            run.map(|(s, f)| (s, f[0])),
        ])
    }

    fn parts(&self) -> impl Iterator<Item = (&'a MarginalMoments, f64)> + '_ {
        self.0.iter().flatten().copied()
    }

    /// The weight of every row, `live` the model's.
    pub(super) fn weight(&self, live: f64) -> f64 {
        self.parts().fold(live, |w, (s, f)| w + f * s.w_sum)
    }

    /// Target `t`'s weight, squared weights and rows, beside the model's.
    pub(super) fn target(&self, t: usize, live: (f64, f64, u64)) -> (f64, f64, u64) {
        self.parts().fold(live, |(w, q, n), (s, f)| {
            if no_weight(f * s.wt[t]) {
                return (w, q, n);
            }
            let rows = s.rows.as_ref().map_or(0, |r| r[t]);
            (w + f * s.wt[t], q + f * f * s.qt[t], n + rows)
        })
    }
}

impl Marginal {
    /// The window, and the model's side of a learned row beside it.
    pub(super) fn beside<'a>(
        &'a mut self,
        x: &'a [f64],
        y: &'a [Option<f64>],
        lam: f64,
        w: f64,
    ) -> (Option<&'a mut Windowed>, LiveOf<'a>) {
        let live = LiveOf {
            x,
            y,
            w,
            lam,
            w_sum: &mut self.w_sum,
            sums: [
                &mut self.wt,
                &mut self.qt,
                &mut self.my,
                &mut self.syy,
                &mut self.mx,
                &mut self.sxx,
                &mut self.sxy,
                &mut self.mx_lo,
                &mut self.my_lo,
            ],
            rows: &mut self.rows_t,
            lag: self.lag.as_deref_mut(),
        };
        (self.win.as_mut(), live)
    }

    /// The bytes the budget counts of the window's next block.
    pub(super) fn next_bytes(&self) -> usize {
        let lag = self.lag.as_ref().map_or(0, |l| l.moments_bytes());
        entry_bytes(self.cfg.n_features, self.cfg.n_targets, lag)
    }

    /// The sums of the window's older rows, none without a window.
    pub(super) fn older(&self) -> Older<'_> {
        self.win
            .as_ref()
            .map_or(Older([None; 2]), |win| Older::of(&win.snaps))
    }

    /// What a learned row does to the window before the model learns it: the
    /// row's place in it, and the weight the model's own sums take the row
    /// at, 0 where sums the window keeps have taken it.
    #[inline(always)]
    pub(super) fn window_row(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        lam: f64,
        w: f64,
    ) -> f64 {
        if self.win.is_none() {
            return w;
        }
        self.windowed_row(x, y, d_clock, lam, w)
    }

    /// Out of line: a row without a window pays the test above alone.
    #[inline(never)]
    fn windowed_row(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        lam: f64,
        w: f64,
    ) -> f64 {
        // A row's lagged products are about the origin its own values set.
        if w > 0.0
            && let Some(lag) = self.lag.as_mut()
        {
            lag.fix_origin(x, y);
        }
        let (Some(win), mut live) = self.beside(x, y, lam, w) else {
            return w;
        };
        if win.snaps.next_is_late() {
            // A row learned late (PLAN 670) goes into the block of its own
            // time, with no step of decay.
            let row = live.row().into_snapshot();
            let went = win.snaps.absorb_late(
                &[lam],
                &mut live,
                |_| None,
                |sums, f, _| {
                    sums.pool_in(&row, &[1.0 / f[0]], true);
                },
            );
            if matches!(went, crate::window::Late::Live { .. }) {
                w
            } else {
                0.0
            }
        } else {
            win.snaps.learn(&mut win.clock, d_clock, &[lam], &mut live);
            w
        }
    }

    /// The model's own sums back to holding no row.
    pub(super) fn clear_rows(&mut self) {
        self.beside(&[], &[], 1.0, 0.0).1.clear();
    }

    /// The moments of feature `j` against target `t` over the window's rows,
    /// or over every row without one.
    pub(super) fn pair_sums(&self, t: usize, j: usize) -> PairSums {
        let sums = self.pooled_sums(t, j);
        match self.win.as_ref().and_then(|w| w.snaps.rounding()) {
            None => sums,
            Some(rounding) => self.judged((t, j), sums, rounding),
        }
    }

    /// [`Self::pair_sums`] as the window's parts pool to them.
    pub(super) fn pooled_sums(&self, t: usize, j: usize) -> PairSums {
        let (i, fi) = (t * self.cfg.n_features + j, self.cfg.feature_at(t, j));
        let live = PairSums {
            w: self.wt[t],
            q: self.qt[t],
            rows: self.rows_t[t],
            mx: (self.mx[fi], self.mx_lo[fi]),
            my: (self.my[t], self.my_lo[t]),
            sxx: self.sxx[fi],
            syy: self.syy[t],
            sxy: self.sxy[i],
        };
        let of = |s: &MarginalMoments| PairSums {
            w: s.wt[t],
            q: s.qt[t],
            rows: s.rows.as_ref().map_or(0, |r| r[t]),
            mx: (s.mx[i], s.mx_lo[i]),
            my: (s.my[t], s.my_lo[t]),
            sxx: s.sxx[i],
            syy: s.syy[t],
            sxy: s.sxy[i],
        };
        match self.older().0 {
            [None, None] => live,
            [Some((s, f)), None] | [None, Some((s, f))] => live.with(&of(s), f),
            // Newest first, each step one more part of the older rows.
            [Some((front, f)), Some((run, g))] => live.with(&of(run), g).with(&of(front), f),
        }
    }

    /// Target `t`'s weight, the sum of its squares and its count of rows, in
    /// the window under one.
    pub(super) fn target_sums(&self, t: usize) -> (f64, f64, u64) {
        self.older()
            .target(t, (self.wt[t], self.qt[t], self.rows_t[t]))
    }

    /// Kish's size `w²/q` of rows of a target: `None` where there are none,
    /// or where the squares have faded below the doubles and the weight has
    /// not. A window counts its rows there instead.
    pub(super) fn kish_of(&self, w: f64, q: f64, rows: u64) -> Option<f64> {
        if no_weight(w) {
            None
        } else if self.win.is_some() && q < f64::MIN_POSITIVE {
            Some(rows as f64)
        } else {
            (q > 0.0).then_some(w * w / q)
        }
    }
}
