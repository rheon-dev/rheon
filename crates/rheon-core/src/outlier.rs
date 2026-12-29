//! How far a value is outside its usual range, and what share of its weight
//! a row that far keeps.
//!
//! A learned row's weight is multiplied by one factor `F` in `(0, 1]` and the
//! row is then learned as it is: no value is changed. With `c` the threshold,
//! a number of scales, `L` a column's limit, `m` a feature's centre and `p`
//! the model's own prediction of the row, made before the row is learned,
//!
//! ```text
//! F = min_j g_j · min_t f_t
//! g_j = min(1, L_j² / (x_j − m_j)²)      a feature
//! f_t = min(1, L_t² / (y_t − p_t)²)      a target
//! ```
//!
//! The factor falls with the square of the distance, so it bounds what a row
//! adds to both kinds of sum a fit keeps: `w f |e| ≤ w L²/|e|` in those the
//! coefficients are read from, and `w f e² ≤ w L²` in those a variance is.
//!
//! # The sums
//!
//! Each column keeps its own. With `w` a row's weight as given, never the
//! reduced one, and `λ` the decay over the clock step before it,
//!
//! ```text
//! W ← λ W,  Q ← λ² Q            then, the row judged,  W ← W + w,  Q ← Q + w²
//! n = W² / Q                    Kish's count of the rows in the scale
//! ```
//!
//! `n` is read before the row is added, and no decay changes it: both of its
//! squares age alike.
//!
//! # The cut
//!
//! A scale read from few rows is uncertain, so the threshold is widened by
//! Student's t to the cut a normal value passes with the chance it passes
//! `c` at a known scale, in Wallace's closed form for `ν` degrees of freedom:
//!
//! ```text
//! q(c, ν)² = ν · expm1(c² ((8ν + 3)/(8ν + 1))² / ν)
//! ```
//!
//! It tends to `c` as `ν` grows and is unbounded as `ν` goes to 0, so one
//! rule holds at every sample size and no number of rows is waited for. From
//! `c = 2` up it is never under the exact quantile over `ν` from 1 to 1000;
//! nearer 1 it is under it by at most 0.32%.
//!
//! # A target ([`TargetScale`])
//!
//! `S` is the decayed mean square of the residuals, each cut at the limit it
//! was judged by (Huber's Proposal 2, in one pass):
//!
//! ```text
//! e  = y − p,  read as 0 where |e| ≤ 8ε max(|y|, |p|)
//! L² = q(c, n)² S               none while S = 0, n = 0 or the column is still
//! f  = 1 if e² ≤ L², else L²/e²
//! S ← (W S + w min(e², L²)) / (W + w)
//! ```
//!
//! # A feature ([`FeatureRange`])
//!
//! `m` and `v` are the decayed mean and variance of the values, each brought
//! to the limit it was judged by. `(n + 1)/(n − 1)` is the unbiased variance
//! `v n/(n − 1)` times the `1 + 1/n` of a new value about an estimated centre:
//!
//! ```text
//! d  = x − m,  read as 0 where |d| ≤ 8ε max(|x|, |m|)
//!                               the first value sets m = x, v = 0
//! L² = q(c, n − 1)² v (n + 1)/(n − 1)     none while v = 0, n ≤ 1 or still
//! g  = 1 if d² ≤ L², else L²/d²
//! d* = d clamped to ±L,  a = w/(W + w)
//! m ← m + a d*,  v ← (1 − a)(v + a d*²)
//! ```
//!
//! Two doubles that close are one value to its last bits, so a column that
//! moves by rounding alone keeps `v = 0`, and has no limit.
//!
//! # A still column
//!
//! Where one exact value holds most of the memory (an indicator, a target
//! that does not move) a scale says nothing of the other values. Boyer and
//! Moore's majority vote, decayed, keeps a candidate `u` and its net weight
//! `g`: on a value `x` of weight `w`,
//!
//! ```text
//! g ← λ g;   x = u: g ← g + w;   else g > w: g ← g − w;   else u ← x, g ← w − g
//! ```
//!
//! `u` holds at least `g` of the memory's weight, so while `g > W/2` it holds
//! over half, and the column has no limit. A value that holds over three
//! quarters always qualifies.
//!
//! # What it guarantees
//!
//! `W S` is the memory's sum of `w min(e², L²)`. The rows capped at a limit
//! no smaller than today's hold a share `P` of the weight with `P L² ≤ S`, so
//! `P ≤ 1/q² ≤ 1/c²`: far values that recur in more of the memory than that
//! widen the range until they are inside it.
//!
//! # What teaches nothing
//!
//! A row of weight 0 changes nothing, the decay included: the next row's step
//! is measured from the row before it. A value that is not finite (or a
//! target with no prediction) has the factor 1; the sums age over its step
//! and take nothing else, so a later row's share of the memory is right.
//!
//! # The ends of the doubles
//!
//! A square past the largest double is read as that double, so no sum is ever
//! infinite: a scale that takes one is too wide to cap anything, and it
//! shrinks as its history does. A factor under the least double is 0;
//! [`reduced_weight`] keeps the row's weight at [`WEIGHT_FLOOR`] at least, so
//! a capped row is never a row of weight 0. Once a decay takes `Q` below the
//! least normal double (511 half-lives after rows of weight 1) `n` cannot be
//! read, and the column has no limit until its next rows give one.
//!
//! `expm1` is the platform's: the factor is continuous in the cut and the
//! sums are contracting means, so a last-bit difference stays one.

use serde::{Deserialize, Serialize};

use crate::WEIGHT_FLOOR;
use crate::comp::{FORGOTTEN, resolved};

/// The threshold `c`, in scales, held as its square.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Threshold {
    c2: f64,
}

impl Threshold {
    /// `c` scales; `None` unless `c` is finite and above 1. At 1 and under,
    /// the share of the memory that can be capped, `1/c²`, is all of it.
    pub fn new(c: f64) -> Option<Self> {
        (c > 1.0 && c.is_finite()).then_some(Self { c2: c * c })
    }

    /// `q(c, ν)²`, the squared cut at `ν > 0` degrees of freedom (the module
    /// docs); infinite where it passes the largest double.
    #[inline]
    pub fn cut_squared(self, nu: f64) -> f64 {
        let r = (8.0 * nu + 3.0) / (8.0 * nu + 1.0);
        nu * (self.c2 * r * r / nu).exp_m1()
    }
}

/// The weight a row is learned with: `w` times its least feature factor and
/// its least target factor (1 for a part it has none of), at least
/// [`WEIGHT_FLOOR`], or `w` itself where that is less, as the weight of a row
/// learned long after its time may be. No weight is raised, a weight of 0
/// stays 0, and nothing else becomes 0.
#[inline]
pub fn reduced_weight(w: f64, feature: f64, target: f64) -> f64 {
    (w * (feature * target)).max(WEIGHT_FLOOR.min(w))
}

/// A target's scale: the decayed mean square of its residuals, each cut at
/// the limit it was judged by. Five numbers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetScale {
    /// `W`, the decayed weight.
    w: f64,
    /// `Q`, the decayed sum of the squared weights.
    q: f64,
    /// `S`, the scale squared.
    s: f64,
    /// `u`, the majority vote's candidate among the target's values.
    u: f64,
    /// `g`, the candidate's net weight.
    g: f64,
}

impl TargetScale {
    /// `L²`, the squared limit a residual is judged by, from the rows held;
    /// infinite where there is none.
    #[inline]
    pub fn limit_squared(&self, c: Threshold) -> f64 {
        let n = kish(self.w, self.q);
        if !(self.s > 0.0 && n > 0.0) || still(self.g, self.w) {
            return f64::INFINITY;
        }
        c.cut_squared(n) * self.s
    }

    /// Judge the target `y` of a row the model predicted as `p`, then learn
    /// it: the factor `f`. `w` is the row's weight as given and `lam` the
    /// decay over the clock step before it (1 for a row learned late, its
    /// weight handed with the decay it has already taken).
    #[inline]
    pub fn learn(&mut self, c: Threshold, y: f64, p: f64, w: f64, lam: f64) -> f64 {
        if !teaches(w) {
            return 1.0;
        }
        self.w *= lam;
        self.q *= lam * lam;
        self.g *= lam;
        if !(y.is_finite() && p.is_finite()) {
            return 1.0;
        }
        let e = resolved(difference(y, p), y, p);
        let e2 = square(e);
        let l2 = self.limit_squared(c);
        let total = self.w + w;
        let (kept, taken) = (self.w / total, w / total);
        self.s = (kept * self.s + taken * e2.min(l2)).min(f64::MAX);
        self.w = total;
        self.q += w * w;
        vote(&mut self.u, &mut self.g, y, w);
        factor(e, e2, l2)
    }
}

/// A feature's range: the decayed mean and variance of its values, each
/// brought to the limit it was judged by. Six numbers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct FeatureRange {
    /// `W`, the decayed weight.
    w: f64,
    /// `Q`, the decayed sum of the squared weights.
    q: f64,
    /// `m`, the centre.
    m: f64,
    /// `v`, the variance about it.
    v: f64,
    /// `u`, the majority vote's candidate among the feature's values.
    u: f64,
    /// `g`, the candidate's net weight.
    g: f64,
}

impl FeatureRange {
    /// `L²`, the squared limit a value's distance from the centre is judged
    /// by, from the rows held; infinite where there is none.
    #[inline]
    pub fn limit_squared(&self, c: Threshold) -> f64 {
        let n = kish(self.w, self.q);
        if !(self.v > 0.0 && n > 1.0) || still(self.g, self.w) {
            return f64::INFINITY;
        }
        c.cut_squared(n - 1.0) * self.v * ((n + 1.0) / (n - 1.0))
    }

    /// Judge the value `x`, then learn it: the factor `g`. `w` and `lam` as
    /// [`TargetScale::learn`] takes them.
    #[inline]
    pub fn learn(&mut self, c: Threshold, x: f64, w: f64, lam: f64) -> f64 {
        if !teaches(w) {
            return 1.0;
        }
        self.w *= lam;
        self.q *= lam * lam;
        self.g *= lam;
        if !x.is_finite() {
            return 1.0;
        }
        let d = resolved(difference(x, self.m), x, self.m);
        let d2 = square(d);
        let l2 = self.limit_squared(c);
        let far = d2 > l2;
        let step = if far { l2.sqrt().copysign(d) } else { d };
        let total = self.w + w;
        let (kept, taken) = (self.w / total, w / total);
        // m + a·d* = (m + d*) − (1 − a)·d*. Once the history keeps less than
        // a rounding of the row's share, the first form loses the row to the
        // rounding of a far centre, and the second is exact.
        self.m = if kept < FORGOTTEN {
            let to = if far { self.m + step } else { x };
            to - kept * step
        } else {
            self.m + taken * step
        };
        self.v = kept * (self.v + taken * d2.min(l2)).min(f64::MAX);
        self.w = total;
        self.q += w * w;
        vote(&mut self.u, &mut self.g, x, w);
        factor(d, d2, l2)
    }
}

/// Whether a row of weight `w` is one to learn: a weight above 0, and finite.
#[inline]
fn teaches(w: f64) -> bool {
    w > 0.0 && w.is_finite()
}

/// Kish's count `W²/Q`; 0 where nothing is held, or where the decay has taken
/// `Q` below the least normal double and with it the count's digits.
#[inline]
fn kish(w: f64, q: f64) -> f64 {
    if q < f64::MIN_POSITIVE {
        return 0.0;
    }
    w * w / q
}

/// Whether the majority vote's candidate, of net weight `g`, holds over half
/// of the weight `w`.
#[inline]
fn still(g: f64, w: f64) -> bool {
    g > 0.5 * w
}

/// Boyer and Moore's vote: the value `x` of weight `w` for the candidate `u`
/// of net weight `g`, or against it.
#[inline]
fn vote(u: &mut f64, g: &mut f64, x: f64, w: f64) {
    if x == *u {
        *g += w;
    } else if *g > w {
        *g -= w;
    } else {
        *u = x;
        *g = w - *g;
    }
}

/// `a − b`, brought to the largest double where it passes it.
#[inline]
fn difference(a: f64, b: f64) -> f64 {
    (a - b).clamp(-f64::MAX, f64::MAX)
}

/// `d²`, at most the largest double.
#[inline]
fn square(d: f64) -> f64 {
    (d * d).min(f64::MAX)
}

/// `min(1, L²/d²)`, `d2` the square of `d` as [`square`] reads it. Where that
/// is not `d²` the ratio is taken before it is squared.
#[inline]
fn factor(d: f64, d2: f64, l2: f64) -> f64 {
    if d2 <= l2 {
        1.0
    } else if d2 < f64::MAX {
        l2 / d2
    } else {
        let r = l2.sqrt() / d.abs();
        r * r
    }
}

#[cfg(test)]
mod tests;
