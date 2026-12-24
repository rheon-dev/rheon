//! The level a quantile fit is served with (PLAN 889): what its own
//! residuals say its intercept is off by.
//!
//! **The condition.** A fit of the `τ`-quantile with an intercept solves
//! `F(0) = τ`, `F` the weighted distribution of its rows' residuals: the
//! subgradient condition of the check loss in the intercept. Neither step the
//! stream takes solves it exactly. A least-squares row fits the mean, and a
//! Newton row the check loss smoothed over a band. So the prediction served is
//! the fit's plus the constant that solves it for the residuals at the fit as
//! it stands, `Q_τ`, shrunk by how surely they say it is not 0:
//!
//! ```text
//! d = F(0) − τ,   se² = τ(1 − τ)/m,   m = (Σ v)²/Σ v²
//! level = max(0, 1 − se²/d²) · Q_τ
//! ```
//!
//! A fit at its level has `E[d²] = se²`, one off it by `δ` has `δ² + se²`, so
//! the factor is the share `δ²/(δ² + se²)` the best linear shrinkage keeps,
//! read off the one `d` there is: 0 within a standard error of the level and
//! continuous past it.
//!
//! **While the first rows are held** (`RefitBuf`, the rows the refit waits
//! for) the residuals are read exactly: every held row's at the fit as it
//! stands ([`held_level`]). The fit has seen those rows, so its residuals of
//! them are smaller than a new row's, by `1 − p/m` in expectation at `p`
//! coefficients: the level is divided by it, and there is none where `m` is
//! not past `p + 1`.
//!
//! **After them** the rows are gone, and a residual against the fit of its own
//! row is not one against the fit of today. To first order it is off by what
//! the fit has moved since, and all rows alike by what it moved at the
//! features' centre:
//!
//! ```text
//! ω ← ω + (b₀' − b₀) + (β' − β)·x̄        at each change of the fit
//! v = r + ω                               each row's, at its own ω
//! level = max(0, 1 − se²/d²) · (Q_τ(v) − ω),   d = F_v(ω) − τ
//! ```
//!
//! So [`LevelStore`] holds `v`, in a sketch, and a move of the fit moves the
//! point it is read at and no row. Without `ω` a fit that jumps is served its
//! own move twice, once in the coefficients and once in the residuals it left
//! behind, until they are forgotten.
//!
//! The sketch's buckets are 2.2% of a value's distance from 0 wide, so it
//! holds `v − origin`, and `origin` moves to `ω` once the two are further
//! apart than the residuals' scale, each bucket's weight spread over its
//! width. Only `ω − origin` is ever needed.

use serde::{Deserialize, Serialize};

use crate::huber_refit::{Rows, fitted, kish_of_weights, side_anchors, weighted_select_by};
use crate::stats::{LevelSketch, share_between};
use crate::{EwDiag, EwQuantile};

/// The share of a level served, `max(0, 1 − se²/d²)` with `se² = τ(1 − τ)/m`,
/// `per_row` being `1/m`.
fn kept(d: f64, tau: f64, per_row: f64) -> f64 {
    let (d2, se2) = (d * d, tau * (1.0 - tau) * per_row);
    if d2 > se2 { 1.0 - se2 / d2 } else { 0.0 }
}

/// What `p` coefficients fitted to rows of Kish's size `m` shrink their
/// residuals by, undone: `1/(1 − p/m)`, and `None` where `m` is not past
/// `p + 1`.
fn unshrunk(p: usize, m: f64) -> Option<f64> {
    let p = p as f64;
    (m > p + 1.0).then(|| 1.0 / (1.0 - p / m))
}

/// The level of the rows a refit holds, at the coefficients `b` (the module
/// docs): 0 where they are no fit.
pub(super) fn held_level(rows: &Rows<'_>, b: &[f64], intercept: bool, tau: f64) -> f64 {
    let v = rows.decayed_weights();
    let m = kish_of_weights(&v);
    let Some(scale) = unshrunk(b.len(), m) else {
        return 0.0;
    };
    let r = residuals(rows, b, intercept);
    if !r.iter().all(|r| r.is_finite()) {
        return 0.0;
    }
    let total: f64 = v.iter().sum();
    let below = weight_below_0(&r, &v, total);
    let share = kept(below / total - tau, tau, 1.0 / m);
    if share > 0.0 {
        share * scale * midpoint_quantile(&r, &v, tau * total)
    } else {
        0.0
    }
}

/// The weight of `r` under 0 as [`midpoint_quantile`]'s inverse reads it,
/// linear between the midpoints of the values either side. Counted, it would
/// jump by a row's weight on the sign of a residual at its rounding, and a
/// Newton step held at a row's own residual leaves that row there.
fn weight_below_0(r: &[f64], v: &[f64], total: f64) -> f64 {
    // The nearest value on either side, its weight, and all of it up to 0.
    let (mut under, mut over): (Option<(f64, f64)>, Option<(f64, f64)>) = (None, None);
    let mut upto = 0.0;
    for (&r, &v) in r.iter().zip(v) {
        if v <= 0.0 {
            continue;
        }
        let near = if r <= 0.0 { &mut under } else { &mut over };
        upto += if r <= 0.0 { v } else { 0.0 };
        match near {
            Some((n, w)) if *n == r => *w += v,
            Some((n, _)) if n.abs() < r.abs() => {}
            _ => *near = Some((r, v)),
        }
    }
    let under = under.map(|(n, w)| (n, upto - 0.5 * w));
    let over = over.map(|(n, w)| (n, upto + 0.5 * w));
    share_between(under, over, 0.0, total)
}

fn residuals(rows: &Rows<'_>, b: &[f64], intercept: bool) -> Vec<f64> {
    (0..rows.len())
        .map(|i| rows.y(i) - fitted(b, rows.x(i), intercept))
        .collect()
}

/// The value at which the running weight of `r`, sorted, is `target`: each
/// value at the midpoint of its own weight, equal ones taken together, and
/// linear between two. 0 where no row has weight.
fn midpoint_quantile(r: &[f64], v: &[f64], target: f64) -> f64 {
    let Some((at, below, upto)) = weighted_select_by(r, v, target) else {
        return 0.0;
    };
    let mid = 0.5 * (below + upto);
    let past = mid >= target;
    // The next value on the other side of the target, and its weight.
    let mut next: Option<(f64, f64)> = None;
    for (&r, &v) in r.iter().zip(v) {
        if v > 0.0 && if past { r < at } else { r > at } {
            match &mut next {
                Some((n, w)) if r == *n => *w += v,
                Some((n, _)) if (r < *n) == past => {}
                _ => next = Some((r, v)),
            }
        }
    }
    let here = Some((at, mid));
    let (under, over) = if past {
        (next.map(|(n, w)| (n, below - 0.5 * w)), here)
    } else {
        (here, next.map(|(n, w)| (n, upto + 0.5 * w)))
    };
    crate::stats::between_midpoints(under, over, target).unwrap_or(0.0)
}

/// One target's residuals once no row of it is held, each re-centred by what
/// the fit has moved since (the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct LevelStore {
    /// `v − origin` of each row at its decayed weight.
    sketch: LevelSketch,
    /// `ω − origin`: where the fit as it stands is on the sketch.
    moved: f64,
    /// `Σ v²/(Σ v)²` over the rows' decayed weights, `1/m`: a decay does not
    /// move it. 1 while no row is held.
    per_row: f64,
    /// `x̄`, the features' means over every row learned, where the fit keeps
    /// none for its scales.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    centre: Option<EwDiag>,
}

impl LevelStore {
    pub(super) fn new() -> Self {
        Self {
            sketch: LevelSketch::new(1.0, 1.0),
            moved: 0.0,
            per_row: 1.0,
            centre: None,
        }
    }

    /// Whether the store keeps the features' means: of so many features, or
    /// not.
    pub(super) fn keep_centre(&mut self, features: Option<usize>) {
        self.centre = features.map(|k| self.centre.take().unwrap_or_else(|| EwDiag::new(k)));
    }

    /// The means a store that keeps them starts from, over rows of weight `w`.
    pub(super) fn start_centre(&mut self, mean: impl Fn(usize) -> f64, w: f64) {
        if let Some(c) = &mut self.centre {
            let to = c.parts_mut().0;
            to.iter_mut().enumerate().for_each(|(i, m)| *m = mean(i));
            c.set_n_eff(w);
        }
    }

    pub(super) fn centre(&self) -> Option<&EwDiag> {
        self.centre.as_ref()
    }

    pub(super) fn centre_mut(&mut self) -> Option<&mut EwDiag> {
        self.centre.as_mut()
    }

    /// The residuals held become those of [`Self::of`].
    pub(super) fn rebuild(&mut self, rows: &Rows<'_>, b: &[f64], intercept: bool) {
        let centre = self.centre.take();
        *self = Self::of(rows, b, intercept);
        self.centre = centre;
    }

    /// And those of [`Self::of_sizes`].
    pub(super) fn rebuild_of_sizes(&mut self, sizes: &EwQuantile, below: f64, m: f64) {
        let centre = self.centre.take();
        *self = Self::of_sizes(sizes, below, m);
        self.centre = centre;
    }

    /// The store of the rows let go, at the coefficients `b` that stand: each
    /// row's residual, divided by `1 − p/m` as [`held_level`] divides its
    /// level, and as it is where `m` is not past `p + 1`. Empty where `b` is
    /// no fit, or none.
    fn of(rows: &Rows<'_>, b: &[f64], intercept: bool) -> Self {
        if b.is_empty() {
            return Self::new();
        }
        let v = rows.decayed_weights();
        let m = kish_of_weights(&v);
        let mut r = residuals(rows, b, intercept);
        let scale = unshrunk(b.len(), m).unwrap_or(1.0);
        r.iter_mut().for_each(|r| *r *= scale);
        if !(m > 0.0 && r.iter().all(|r| r.is_finite())) {
            return Self::new();
        }
        let (neg, pos) = side_anchors(&r, &v);
        let mut sketch = LevelSketch::new(neg, pos);
        for (&r, &v) in r.iter().zip(&v) {
            sketch.add(r, v);
        }
        Self {
            sketch,
            moved: 0.0,
            per_row: 1.0 / m,
            centre: None,
        }
    }

    /// The store a state saved before it goes on with, from the sketch of its
    /// residuals' sizes `|r|`, which held no sign: `below` of each bucket's
    /// weight below 0 and the rest above it, `m` its rows' Kish size.
    fn of_sizes(sizes: &EwQuantile, below: f64, m: f64) -> Self {
        let mut to = Self::new();
        sizes.each(|size, w| {
            to.sketch.add(-size, below * w);
            to.sketch.add(size, (1.0 - below) * w);
        });
        if m >= 1.0 && m.is_finite() {
            to.per_row = 1.0 / m;
        }
        to
    }

    #[inline]
    pub(super) fn age(&mut self, lam: f64) {
        self.sketch.age(lam);
    }

    /// A row's residual `r` against the fit it was predicted with, at its
    /// weight `w`, the rows before it aged.
    #[inline]
    pub(super) fn add(&mut self, r: f64, w: f64) {
        let v = r + self.moved;
        if !(v.is_finite() && w > 0.0 && w.is_finite()) {
            return;
        }
        let share = w / (self.sketch.weight() + w);
        let old = 1.0 - share;
        self.per_row = old * old * self.per_row + share * share;
        self.sketch.add(v, w);
    }

    /// The fit has moved by `by` at the features' centre: `ω` moves with it,
    /// and `origin` to it once they are further apart than the residuals'
    /// scale `s`, or at once where there is none.
    pub(super) fn follow(&mut self, by: f64, s: Option<f64>) {
        let to = self.moved + by;
        if !to.is_finite() {
            return;
        }
        self.moved = to;
        if to.abs() > s.unwrap_or(0.0) {
            self.sketch = self.sketch.moved(-to);
            self.moved = 0.0;
        }
    }

    /// The level at the fit as it stands.
    #[inline]
    pub(super) fn level(&self, tau: f64) -> f64 {
        self.sketch
            .off(self.moved, tau, |d| kept(d, tau, self.per_row))
    }

    /// Whether a restored store is one this build writes, `features` as
    /// [`Self::keep_centre`] takes them.
    pub(super) fn has_shape(&self, features: Option<usize>) -> bool {
        self.sketch.has_shape()
            && self.centre.as_ref().map(EwDiag::k) == features
            && self.moved.is_finite()
            && self.per_row > 0.0
            && self.per_row <= 1.0 + 1e-9
    }

    pub(super) fn held_bytes(&self) -> u64 {
        let own = std::mem::size_of::<Self>() - std::mem::size_of::<LevelSketch>();
        let centre = self
            .centre
            .as_ref()
            .map_or(0, |c| 3 * c.k() * size_of::<f64>());
        self.sketch.held_bytes() + (own + centre) as u64
    }
}

#[cfg(test)]
#[path = "quantile_level_tests.rs"]
mod tests;
