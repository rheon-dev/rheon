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
//! for the two variances and the covariance of a pair ([`crate::ewcov`]'s
//! `pool` module has the account). A lagged moment is a plain mean over the
//! target's rows about a fixed origin ([`crate::LagOrigin`]), so it pools as
//! `a C1 + b C2`.

use super::*;
use crate::ewcov::pool::{no_weight, pooled_mean, pooled_variance};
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
}

crate::pack_fields!(MarginalMoments {
    w_sum,
    wt,
    qt,
    my,
    syy,
    mx,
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
            syy: per,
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
            my: &self.my,
            syy: &self.syy,
            mx: &self.mx,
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
                &self.wt, &self.qt, &self.my, &self.syy, &self.mx, &self.sxx, &self.sxy,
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
/// per target a weight, its squares, a mean, a variance, a count of rows and
/// three numbers a feature.
fn entry_bytes(p: usize, t: usize, lag: usize) -> usize {
    (1 + (5 + 3 * p) * t) * std::mem::size_of::<f64>() + lag
}

/// The numbers a pooling reads of one set of rows; `syy`, `sxx` and `sxy`
/// empty in a row alone, whose `mx` holds each feature once.
#[derive(Clone, Copy)]
struct View<'a> {
    wt: &'a [f64],
    my: &'a [f64],
    syy: &'a [f64],
    mx: &'a [f64],
    sxx: &'a [f64],
    sxy: &'a [f64],
}

/// Where a pooling writes, laid out as [`View`].
struct Out<'a> {
    wt: &'a mut [f64],
    my: &'a mut [f64],
    syy: &'a mut [f64],
    mx: &'a mut [f64],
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
    let p = newer.mx.len() / n.max(1);
    let row = block.sxx.is_empty();
    for t in 0..n {
        let r = t * p..(t + 1) * p;
        let its = if row { 0..p } else { r.clone() };
        let (w1, w2) = (newer.wt[t], f * block.wt[t]);
        let (m, sx, sc) = (
            &mut out.mx[r.clone()],
            &mut out.sxx[r.clone()],
            &mut out.sxy[r.clone()],
        );
        if no_weight(w2) {
            (out.wt[t], out.my[t], out.syy[t]) = (w1, newer.my[t], newer.syy[t]);
            m.copy_from_slice(&newer.mx[r.clone()]);
            sx.copy_from_slice(&newer.sxx[r.clone()]);
            sc.copy_from_slice(&newer.sxy[r]);
            continue;
        }
        let m2 = &block.mx[its];
        if no_weight(w1) {
            (out.wt[t], out.my[t]) = (w2, block.my[t]);
            m.copy_from_slice(m2);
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
        let (my1, my2) = (newer.my[t], block.my[t]);
        let dy = my2 - my1;
        let syy2 = if row { 0.0 } else { block.syy[t] };
        out.wt[t] = w;
        out.syy[t] = pooled_variance(a * newer.syy[t] + b * syy2, dy, my1, my2, a, b);
        out.my[t] = pooled_mean(my1, (my2, 0.0), dy, a, b).0;
        let own = [
            &newer.mx[r.clone()],
            &newer.sxx[r.clone()],
            &newer.sxy[r.clone()],
        ];
        let mix = (a, b, a * b * dy);
        if row {
            pool_pairs(mix, own, m2, None, m, sx, sc);
        } else {
            let theirs = (&block.sxx[r.clone()], &block.sxy[r]);
            pool_pairs(mix, own, m2, Some(theirs), m, sx, sc);
        }
    }
}

/// One target's pairs of [`pool`]: `own` the newer rows' means, variances and
/// covariances, `m2` and `theirs` the block's, a row's having none.
#[inline(always)]
fn pool_pairs(
    (a, b, ab_dy): (f64, f64, f64),
    [m1, s1, c1]: [&[f64]; 3],
    m2: &[f64],
    theirs: Option<(&[f64], &[f64])>,
    m: &mut [f64],
    sx: &mut [f64],
    sc: &mut [f64],
) {
    let p = m.len();
    let (m1, s1, c1, m2) = (&m1[..p], &s1[..p], &c1[..p], &m2[..p]);
    let (sx, sc) = (&mut sx[..p], &mut sc[..p]);
    let ab = a * b;
    let mut near = false;
    match theirs {
        None => {
            for j in 0..p {
                let d = m2[j] - m1[j];
                near |= (d != 0.0) & (d.abs() <= crate::comp::threshold(m2[j], m1[j]));
                sx[j] = a * s1[j] + ab * d * d;
                sc[j] = a * c1[j] + ab_dy * d;
            }
        }
        Some((s2, c2)) => {
            let (s2, c2) = (&s2[..p], &c2[..p]);
            for j in 0..p {
                let d = m2[j] - m1[j];
                near |= (d != 0.0) & (d.abs() <= crate::comp::threshold(m2[j], m1[j]));
                sx[j] = (a * s1[j] + b * s2[j]) + ab * d * d;
                sc[j] = (a * c1[j] + b * c2[j]) + ab_dy * d;
            }
        }
    }
    // The mean from the heavier side, as `pooled_mean` forms it.
    if a >= b {
        for j in 0..p {
            m[j] = m1[j] + (b * (m2[j] - m1[j]) + 0.0);
        }
    } else {
        for j in 0..p {
            m[j] = m2[j] + (-(a * (m2[j] - m1[j])) + 0.0);
        }
    }
    if near {
        for j in 0..p {
            let was = match theirs {
                None => a * s1[j],
                Some((s2, _)) => a * s1[j] + b * s2[j],
            };
            sx[j] = pooled_variance(was, m2[j] - m1[j], m1[j], m2[j], a, b);
        }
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
            (&mut out.syy, &self.syy),
            (&mut out.mx, &self.mx),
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
                syy: &mut out.syy,
                mx: &mut out.mx,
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
        // The dimensions `MarginalMoments` writes: the seven vectors', then
        // whether the counts are there and how many, then the lag moments'.
        let [t, _, _, _, fx, _, pt, 1, _, lags @ ..] = of else {
            return false;
        };
        let (t, pt) = (*t, *pt);
        if t == 0 || of[..9] != [t, t, t, t, pt, pt, pt, 1, t] || *fx != pt {
            return false;
        }
        let p = pt / t;
        let (row, its_lags) = match its {
            [t2, 0, t3, 0, p2, 0, 0, 0, lags @ ..] if (*t2, *t3, *p2) == (t, t, p) => (true, lags),
            whole if whole.len() >= 9 && whole[..9] == of[..9] => (false, &whole[9..]),
            _ => return false,
        };
        if lags != its_lags {
            return false;
        }
        let f = f.first().copied().unwrap_or(1.0);
        // `w_sum`, `wt`, `qt`, `my`, `syy`, `mx`, `sxx`, `sxy`, `rows`.
        let sums = 1 + 5 * t + 3 * pt;
        let own = Laid::of(&newer[..sums], t, pt);
        let (theirs, taken) = if row {
            let wt = &block[1..1 + t];
            let my = &block[1 + t..1 + 2 * t];
            let mx = &block[1 + 2 * t..1 + 2 * t + p];
            let none = &block[..0];
            let view = View {
                wt,
                my,
                syy: none,
                mx,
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
        let (syy, rest) = rest.split_at_mut(t);
        let (mx, rest) = rest.split_at_mut(pt);
        let (sxx, rest) = rest.split_at_mut(pt);
        let (sxy, rows) = rest.split_at_mut(pt);
        pool(
            &mut Out {
                wt,
                my,
                syy,
                mx,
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
        let (my, rest) = rest.split_at(t);
        let (syy, rest) = rest.split_at(t);
        let (mx, rest) = rest.split_at(pt);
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
        let [wt, qt, my, syy, mx, sxx, sxy, _, _] = &self.sums;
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
            (&mut out.syy, syy),
            (&mut out.mx, mx),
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
        out.dim(0);
        out.dim(self.x.len());
        if self.w > 0.0 {
            out.f64s(self.x);
        } else {
            self.x.iter().for_each(|_| out.f64(0.0));
        }
        out.dim(0);
        out.dim(0);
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
        let dx = (self.mx.0 - older.mx.0) + self.mx.1;
        let dy = (self.my.0 - older.my.0) + self.my.1;
        Self {
            w,
            q,
            rows,
            mx: pooled_mean(older.mx.0, self.mx, dx, a, b),
            my: pooled_mean(older.my.0, self.my, dy, a, b),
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
            mx: (s.mx[i], 0.0),
            my: (s.my[t], 0.0),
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
