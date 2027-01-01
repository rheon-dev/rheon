//! [`crate::ewcov::pool`] of the variances alone: two sets of rows a diagonal
//! accumulator holds ([`EwCovDiag`]), pooled as the diagonal of the whole
//! co-moments is, to the bit.

use super::EwCovDiag;
use crate::Runs;
use crate::ewcov::pool::{
    Means, copy_or_zero, difference, differences, no_weight, pooled_mean, pooled_means,
    pooled_square, pooled_variance,
};
use crate::window::DiagMoments;

/// `v = a v1 + b v2 + a b d²`, `v2` empty in a row alone, where a
/// difference within a rounding of the means is none ([`pooled_variance`]).
fn pool_variances(
    v: &mut [f64],
    (m1, v1): (&[f64], &[f64]),
    (m2, v2): (&[f64], &[f64]),
    d: &[f64],
    near: bool,
    (a, b): (f64, f64),
) {
    let ab = a * b;
    if v2.is_empty() {
        for ((v, &x), &d) in v.iter_mut().zip(v1).zip(d) {
            *v = a * x + ab * d * d;
        }
    } else {
        for (((v, &x), &y), &d) in v.iter_mut().zip(v1).zip(v2).zip(d) {
            *v = (a * x + b * y) + ab * d * d;
        }
    }
    if near {
        for (i, v) in v.iter_mut().enumerate() {
            let was = match v2.get(i) {
                Some(y) => a * v1[i] + b * y,
                None => a * v1[i],
            };
            *v = pooled_variance(was, d[i], m1[i], m2[i], a, b);
        }
    }
}

/// [`crate::ewcov::pool::pool_moment_words`] of two [`DiagMoments`].
pub(crate) fn pool_diag_words(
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
    let (m1, rest) = Means::of(&newer[1..], k, true);
    let (v1, own) = rest.split_at(k);
    let (m2, rest) = Means::of(&block[1..], k, !row);
    let (v2, theirs) = rest.split_at(if row { 0 } else { k });
    let (head, rest) = out.split_at_mut(1 + k);
    let (m_lo, rest) = rest.split_at_mut(k);
    let (v, tail) = rest.split_at_mut(k);
    tail[0] = f64::from_bits(own[0].to_bits() + theirs[0].to_bits());
    tail[1] = f * f * theirs[1] + own[1];
    if no_weight(w1) {
        head[0] = w2;
        head[1..].copy_from_slice(m2.hi);
        copy_or_zero(m_lo, m2.lo);
        if row {
            v.fill(0.0);
        } else {
            v.copy_from_slice(v2);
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
    // The means' differences are kept where the variances go until both are
    // formed.
    let near = differences(v, m1, m2);
    pooled_means((&mut head[1..], m_lo), (m1, m2), v, a, b);
    if near {
        let d = v.to_vec();
        pool_variances(v, (m1.hi, v1), (m2.hi, v2), &d, near, (a, b));
        return;
    }
    let ab = a * b;
    if row {
        for (v, &x) in v.iter_mut().zip(v1) {
            let d = *v;
            *v = a * x + ab * d * d;
        }
    } else {
        for ((v, &x), &y) in v.iter_mut().zip(v1).zip(v2) {
            let d = *v;
            *v = (a * x + b * y) + ab * d * d;
        }
    }
}

impl DiagMoments {
    /// `cov`'s own sums decayed by `lam`, as an entry of a window whose sums
    /// they are ([`crate::Moments::held`]).
    pub(crate) fn held(cov: &EwCovDiag, lam: f64) -> Self {
        Self {
            ql: None,
            m_lo: cov.m_lo.clone(),
            prior: (cov.precision_prior > 0.0).then_some(cov.precision_scale),
            ..Self::of(cov, lam)
        }
    }

    /// The means, each a pair.
    fn pairs(&self) -> Means<'_> {
        Means {
            hi: &self.m,
            lo: &self.m_lo,
        }
    }

    /// A row alone: its own mean, and no variance, which are not kept.
    pub(crate) fn is_row(&self) -> bool {
        self.v.is_empty() && !self.m.is_empty()
    }

    /// Sums over `k` slots that hold no row.
    pub(crate) fn none(k: usize, prior: Option<f64>) -> Self {
        Self {
            w: 0.0,
            m: vec![0.0; k],
            m_lo: vec![0.0; k],
            v: vec![0.0; k],
            rows: Some(0),
            q: Some(0.0),
            ql: None,
            prior,
        }
    }

    /// Whether this is an entry a window over `k` slots holds
    /// ([`crate::Moments::fits`]).
    pub(crate) fn fits(&self, k: usize, row: bool, prior: bool) -> bool {
        self.m.len() == k
            && (self.v.len() == k && self.m_lo.len() == k
                || row && self.is_row() && self.m_lo.is_empty())
            && self.w.is_finite()
            && self.w >= 0.0
            && self.rows.is_some()
            && self.ql.is_none()
            && self.prior.is_some() == prior
    }

    /// The rows of `other` too, as sums ([`crate::window::Aggregate`]).
    pub(crate) fn pool_in(&mut self, other: &Self, f: f64, older: bool) {
        let k = self.m.len();
        let (w1, w2) = (self.w, f * other.w);
        if no_weight(w2) || other.m.len() != k {
            return;
        }
        self.q = pooled_square(other.q, f, self.q);
        self.rows = Some(self.rows.unwrap_or(0) + other.rows.unwrap_or(0));
        if no_weight(w1) {
            self.w = w2;
            self.m.copy_from_slice(&other.m);
            copy_or_zero(&mut self.m_lo, &other.m_lo);
            if other.is_row() {
                self.v.fill(0.0);
            } else {
                self.v.copy_from_slice(&other.v);
            }
            self.prior = other.prior;
            return;
        }
        let w = w1 + w2;
        let (a, b) = (w1 / w, w2 / w);
        self.w = w;
        self.prior = if older {
            other.prior.map(|s| b * s)
        } else {
            self.prior.map(|s| a * s)
        };
        let mut d = vec![0.0; k];
        let near = differences(&mut d, self.pairs(), other.pairs());
        let v1 = std::mem::replace(&mut self.v, vec![0.0; k]);
        let theirs = (other.m.as_slice(), other.v.as_slice());
        pool_variances(&mut self.v, (&self.m, &v1), theirs, &d, near, (a, b));
        let (theirs, lows) = (other.pairs(), self.m.iter_mut().zip(&mut self.m_lo));
        for (i, ((m, lo), &d)) in lows.zip(&d).enumerate() {
            (*m, *lo) = pooled_mean((*m, *lo), theirs.get(i), d, a, b);
        }
    }
}

impl EwCovDiag {
    /// [`crate::EwCov::clear_rows`].
    pub(crate) fn clear_rows(&mut self) {
        self.w_sum = 0.0;
        self.q_sum = crate::sqsum::KishSum::of(Some(0.0));
        self.q_lo = None;
        self.precision_scale = 1.0;
        self.rows_learned = 0;
        self.m.fill(0.0);
        self.m_lo.fill(0.0);
        self.v.fill(0.0);
        self.runs = Runs::off();
    }

    /// [`crate::EwCov::begin_with`].
    pub(crate) fn begin_with(&mut self, w: f64) {
        if w > 0.0 {
            self.precision_scale = w / self.w_sum;
        }
    }

    /// [`crate::EwCov::judge`].
    #[cold]
    pub(crate) fn judge(&mut self, bounds: &[f64], f: f64) {
        for (v, &bound) in self.v.iter_mut().zip(bounds) {
            if crate::window::inside(*v, self.w_sum, f * bound) {
                *v = 0.0;
            }
        }
    }

    /// [`crate::EwCov::set_pooled`], the diagonal of its moments to the bit.
    pub(crate) fn set_pooled(&mut self, live: &EwCovDiag, older: &DiagMoments, f: f64) {
        let k = live.k;
        self.k = k;
        for v in [&mut self.m, &mut self.m_lo, &mut self.v] {
            v.resize(k, 0.0);
        }
        self.prior_scale = live.prior_scale;
        self.precision_prior = live.precision_prior;
        self.q_lo = None;
        self.runs = Runs::off();
        if no_weight(f * older.w) {
            self.m.copy_from_slice(&live.m);
            self.m_lo.copy_from_slice(&live.m_lo);
            self.v.copy_from_slice(&live.v);
            self.w_sum = live.w_sum;
            self.q_sum = live.q_sum;
            self.rows_learned = live.rows_learned;
            self.precision_scale = live.precision_scale;
            return;
        }
        let (w1, w2) = (f * older.w, live.w_sum);
        let w = w1 + w2;
        let (a, b) = (w1 / w, w2 / w);
        let ab = a * b;
        let (m1, lo1, v1) = (&older.m[..k], &older.m_lo[..k], &older.v[..k]);
        let (m2, lo2, v2) = (&live.m[..k], &live.m_lo[..k], &live.v[..k]);
        for i in 0..k {
            let (own1, own2) = ((m1[i], lo1[i]), (m2[i], lo2[i]));
            let d = difference(own1, own2);
            let was = a * v1[i] + b * v2[i];
            self.v[i] = if d != 0.0 && d.abs() <= crate::comp::threshold(m2[i], m1[i]) {
                pooled_variance(was, d, m1[i], m2[i], a, b)
            } else {
                was + ab * d * d
            };
            (self.m[i], self.m_lo[i]) = pooled_mean(own1, own2, d, a, b);
        }
        self.w_sum = w;
        self.q_sum = crate::sqsum::KishSum::of(pooled_square(older.q, f, live.q_sum()));
        self.rows_learned = live.rows_learned + older.rows.unwrap_or(0);
        self.precision_scale = a * older.prior.unwrap_or(1.0);
    }
}
