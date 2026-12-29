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
//! Each target keeps its own, since a target can be absent from a row; the
//! features of a row are all there or the row teaches none of them, so they
//! share theirs. With `ω` what a row counts for in the range and `λ` the decay
//! over the clock step before it,
//!
//! ```text
//! W ← λ W,  Q ← λ² Q            then, the row judged,  W ← W + ω,  Q ← Q + ω²
//! n = W² / Q                    Kish's count of the rows in the scale
//! ```
//!
//! `n` is read before the row is added, and no decay changes it: both of its
//! squares age alike. A feature's value says as much of its range on every
//! row, so there `ω = w`, the row's weight as given and never the reduced one.
//! What a residual says of the noise depends on what the fit knew
//! (*A target*).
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
//! e   = y − p
//! G   ← λ G,  ω = w G
//! L²  = q(c, n)² S              none while S = 0, n = 0 or the column is still
//! far = e² > L²  and  |e| > 8ε max(|y|, |p|)
//! f   = L²/e² if far, else 1;   e*² = L² if far, else e²
//! S ← (W S + ω e*²) / (W + ω),  then  G ← G + w
//! ```
//!
//! `G` is the decayed weight, as given, of the rows before this one that had
//! the target, those the model had no prediction for among them: what the fit
//! had to go on. A residual measures the noise only as far as the fit knew
//! something. The first of a model that starts from 0 is the target's whole
//! level, and at `ω = w` one such row holds the limit too wide for as long as
//! it stays in the memory, which without a decay is the stream. At `ω = w G`
//! it counts for nothing, and the residuals of a fit of few rows count for
//! little.
//!
//! `G` counts the weight given and not the weight learned. Every row after a
//! far shift of level is capped, and the weight learned fades with the rows
//! before the shift. The rows that say where the level is now would then
//! count for less and less, and a shift of a million scales would take two to
//! three times as long to be believed (8 memories against 3.4 at `c = 3`).
//!
//! A target with several predictions, of a grid of penalties or of feature
//! sets, is judged by one of them: [`leader`] says which.
//!
//! # The features ([`FeatureRanges`])
//!
//! `m` and `v` are the decayed mean and variance of a feature's values, each
//! brought to the limit it was judged by. `(n + 1)/(n − 1)` is the unbiased
//! variance `v n/(n − 1)` times the `1 + 1/n` of a new value about an
//! estimated centre:
//!
//! ```text
//! d   = x − m                   the first value sets m = x, v = 0
//! L²  = q(c, n − 1)² v (n + 1)/(n − 1)     none while v = 0, n ≤ 1 or still
//! far = d² > L²  and  |d| > 8ε max(|x|, |m|)
//! g   = L²/d² if far, else 1;   d* = ±L if far, else d;   a = w/(W + w)
//! m ← m + a d*,  v ← (1 − a)(v + a d*²)
//! ```
//!
//! # Rounding
//!
//! Two doubles within `8ε` of the larger of them are one value to their last
//! bits. A distance that small is therefore never far, however small the
//! scale. The scale and the centre take it as it is, so a column whose real
//! spread is a few rounding steps keeps that spread.
//!
//! What moves by more than `8ε` is read as moving. A column that jitters by
//! twice that around one value has a scale of that size, and if it then
//! starts to vary for real, most of its rows are capped until the scale has
//! grown to them.
//!
//! # A still column
//!
//! Where one value holds most of the memory (an indicator, a target that does
//! not move) a scale says nothing of the other values. Boyer and Moore's
//! majority vote, decayed, keeps a candidate `u` and its net weight `g`: on a
//! value `x` of weight `w`, with `x ≈ u` where `|x − u| ≤ 8ε max(|x|, |u|)`,
//!
//! ```text
//! g ← λ g;   x ≈ u: g ← g + w;   else g > w: g ← g − w;   else u ← x, g ← w − g
//! ```
//!
//! The values within the rounding of `u` hold at least `g` of the memory's
//! weight, so while `g > W/2` they hold over half, and the column has no
//! limit. A value that holds over three quarters always qualifies. So a column
//! that was constant, or constant to its rounding, and starts to move has no
//! limit until the values that moved have a scale of their own. A target's
//! vote takes the row's `ω` for `w`, as its other sums do.
//!
//! # What it guarantees
//!
//! `W S` is the memory's sum of `ω min(e², L²)`. The rows capped at a limit
//! no smaller than today's hold a share `P` of the weight with `P L² ≤ S`, so
//! `P ≤ 1/q² ≤ 1/c²`: far values that recur in more of the memory than that
//! widen the range until they are inside it.
//!
//! # What teaches nothing
//!
//! A row of weight 0 changes nothing, the decay included: the next row's step
//! is measured from the row before it. A target that is not finite, or has no
//! prediction, has the factor 1, and so does a row with a feature that is not
//! finite, for all its features; the sums age over its step and take nothing
//! else, so a later row's share of the memory is right. A target that is there
//! and has no prediction adds its weight to `G`, since the model learns it.
//!
//! # A gap
//!
//! A decay moves no count and no scale, so the first row after a gap is judged
//! by the limit the last row before it was. A feature's later rows meet a
//! wider one, since the row that came back then holds much of the memory. A
//! target's do from the third row on: `G` has aged with the rest, so the first
//! row back counts for little and the second for the first.
//!
//! # The ends of the doubles
//!
//! A square past the largest double is read as that double, so no sum is ever
//! infinite: a scale that takes one is too wide to cap anything, and it
//! shrinks as its history does. Values a model learns are within
//! [`INPUT_BOUND`](crate::INPUT_BOUND), whose square fits, so only a
//! prediction past it gets there. A factor under the least double is 0;
//! [`reduced_weight`] keeps the row's weight at [`WEIGHT_FLOOR`] at least, so
//! a capped row is never a row of weight 0. Once a decay takes `Q` below the
//! least normal double `n` cannot be read, and there is no limit until the
//! next rows give one. That takes a gap of about 510 half-lives after rows of
//! weight 1. A target's `ω` is of the size of a weight squared, and `Q` sums
//! its squares, so there `n` cannot be read either from rows whose weights are
//! all under about 1e-77, nor once one is above about 1e75, where `Q` stays at
//! the largest double: such a target has no limit.
//!
//! `expm1` is the platform's: the factor is continuous in the cut and the
//! sums are contracting means, so a last-bit difference stays one.

use serde::{Deserialize, Serialize};

use crate::WEIGHT_FLOOR;
use crate::comp::{FORGOTTEN, resolved};

mod slots;

pub use slots::{SlotScore, leader};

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
/// learned long after its time may be. No weight is raised, and none above 0
/// becomes 0. A weight that teaches nothing (0, or not a number a row can
/// have) is returned as it is.
#[inline]
pub fn reduced_weight(w: f64, feature: f64, target: f64) -> f64 {
    if !teaches(w) {
        return w;
    }
    (w * (feature * target)).max(WEIGHT_FLOOR.min(w))
}

/// A target's scale: the decayed mean square of its residuals, each cut at
/// the limit it was judged by. Six numbers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetScale {
    /// `G`, the decayed weight, as given, of the rows that had the target.
    given: f64,
    /// `W`, the decayed sum of what each row counts for, `ω`.
    weight: f64,
    /// `Q`, the decayed sum of the squares of `ω`.
    weight_sq: f64,
    /// `S`, the scale squared.
    scale_sq: f64,
    /// `u`, the majority vote's candidate among the target's values.
    majority: f64,
    /// `g`, the candidate's net weight.
    majority_net: f64,
}

impl TargetScale {
    /// Whether these are numbers a scale can hold: each finite, and none but
    /// the vote's candidate below 0. What a loaded state is held to.
    pub fn is_valid(&self) -> bool {
        let sums = [
            self.given,
            self.weight,
            self.weight_sq,
            self.scale_sq,
            self.majority_net,
        ];
        self.majority.is_finite() && sums.into_iter().all(sum)
    }

    /// `L²`, the squared limit a residual is judged by, from the rows held;
    /// infinite where there is none.
    #[inline]
    pub fn limit_squared(&self, c: Threshold) -> f64 {
        let n = kish(self.weight, self.weight_sq);
        if !(self.scale_sq > 0.0 && n > 0.0) || still(self.majority_net, self.weight) {
            return f64::INFINITY;
        }
        c.cut_squared(n) * self.scale_sq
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
        self.given *= lam;
        let omega = w * self.given;
        age(&mut self.weight, &mut self.weight_sq, lam);
        self.majority_net *= lam;
        if !y.is_finite() {
            return 1.0;
        }
        self.given = (self.given + w).min(f64::MAX);
        if !p.is_finite() {
            return 1.0;
        }
        let e = difference(y, p);
        let (e2, l2) = (square(e), self.limit_squared(c));
        let far = e2 > l2 && !one_value(e, y, p);
        if teaches(omega) {
            let total = self.weight + omega;
            let (kept, taken) = (self.weight / total, omega / total);
            let within = if far { l2 } else { e2 };
            self.scale_sq = (kept * self.scale_sq + taken * within).min(f64::MAX);
            self.weight = total;
            self.weight_sq = (self.weight_sq + square(omega)).min(f64::MAX);
            vote(&mut self.majority, &mut self.majority_net, y, omega);
        }
        if far { factor(e, e2, l2) } else { 1.0 }
    }
}

/// The ranges of a row's features: the weight they share, and a
/// [`FeatureRange`] each. Two numbers, and four a feature.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FeatureRanges {
    /// `W`, the decayed weight.
    weight: f64,
    /// `Q`, the decayed sum of the squared weights.
    weight_sq: f64,
    columns: Vec<FeatureRange>,
}

/// One feature's range: the decayed mean and variance of its values, each
/// brought to the limit it was judged by.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct FeatureRange {
    /// `m`, the centre.
    center: f64,
    /// `v`, the variance about it.
    variance: f64,
    /// `u`, the majority vote's candidate among the feature's values.
    majority: f64,
    /// `g`, the candidate's net weight.
    majority_net: f64,
}

impl FeatureRanges {
    /// The ranges of `k` features, of no row yet.
    pub fn new(k: usize) -> Self {
        Self {
            columns: vec![FeatureRange::default(); k],
            ..Self::default()
        }
    }

    /// How many features these are of.
    pub fn features(&self) -> usize {
        self.columns.len()
    }

    /// The rows forgotten: as [`Self::new`].
    pub fn restart(&mut self) {
        (self.weight, self.weight_sq) = (0.0, 0.0);
        self.columns.fill(FeatureRange::default());
    }

    /// Whether these are numbers a range can hold: each finite, and none but
    /// a centre and a vote's candidate below 0. What a loaded state is held
    /// to.
    pub fn is_valid(&self) -> bool {
        let column = |r: &FeatureRange| {
            r.center.is_finite() && r.majority.is_finite() && sum(r.variance) && sum(r.majority_net)
        };
        sum(self.weight) && sum(self.weight_sq) && self.columns.iter().all(column)
    }

    /// `L²/v`, the squared limit in units of a feature's variance, from the
    /// rows held; infinite where they give none.
    #[inline]
    fn limit_in_variances(&self, c: Threshold) -> f64 {
        let n = kish(self.weight, self.weight_sq);
        if n > 1.0 {
            c.cut_squared(n - 1.0) * ((n + 1.0) / (n - 1.0))
        } else {
            f64::INFINITY
        }
    }

    /// Judge the features `xs` of a row, then learn them: the least of their
    /// factors. `w` and `lam` as [`TargetScale::learn`] takes them.
    #[inline]
    pub fn learn(&mut self, c: Threshold, xs: &[f64], w: f64, lam: f64) -> f64 {
        debug_assert_eq!(xs.len(), self.columns.len());
        if !teaches(w) {
            return 1.0;
        }
        age(&mut self.weight, &mut self.weight_sq, lam);
        if !xs.iter().all(|x| x.is_finite()) {
            for r in &mut self.columns {
                r.majority_net *= lam;
            }
            return 1.0;
        }
        let limit = self.limit_in_variances(c);
        let (held, total) = (self.weight, self.weight + w);
        let (kept, taken) = (held / total, w / total);
        let mut least = 1.0_f64;
        for (r, &x) in self.columns.iter_mut().zip(xs) {
            r.majority_net *= lam;
            least = least.min(r.learn(limit, x, w, held, (kept, taken)));
        }
        self.weight = total;
        self.weight_sq += w * w;
        least
    }
}

impl FeatureRange {
    /// `L²`, `limit` being [`FeatureRanges::limit_in_variances`] and `held`
    /// the weight of the rows it is read from.
    #[inline]
    fn limit_squared(&self, limit: f64, held: f64) -> f64 {
        if self.variance > 0.0 && !still(self.majority_net, held) {
            limit * self.variance
        } else {
            f64::INFINITY
        }
    }

    /// Judge the value `x` of a row of weight `w`, then learn it: the factor
    /// `g`. The history keeps the share `kept` of the memory and the row
    /// takes `taken`.
    #[inline]
    fn learn(&mut self, limit: f64, x: f64, w: f64, held: f64, (kept, taken): (f64, f64)) -> f64 {
        let d = difference(x, self.center);
        let (d2, l2) = (square(d), self.limit_squared(limit, held));
        let far = d2 > l2 && !one_value(d, x, self.center);
        let (step, step2) = if far {
            (l2.sqrt().copysign(d), l2)
        } else {
            (d, d2)
        };
        // m + a·d* = (m + d*) − (1 − a)·d*. Once the history keeps less than
        // a rounding of the row's share, the first form loses the row to the
        // rounding of a far centre, and the second is exact.
        self.center = if kept < FORGOTTEN {
            let to = if far { self.center + step } else { x };
            to - kept * step
        } else {
            self.center + taken * step
        };
        self.variance = kept * (self.variance + taken * step2).min(f64::MAX);
        vote(&mut self.majority, &mut self.majority_net, x, w);
        if far { factor(d, d2, l2) } else { 1.0 }
    }
}

/// The decay `lam` over a clock step, on `W` and on `Q`. `Q` takes it twice,
/// never its square, which is under the least double where `Q λ²` need not be.
#[inline]
fn age(weight: &mut f64, weight_sq: &mut f64, lam: f64) {
    *weight *= lam;
    *weight_sq = *weight_sq * lam * lam;
}

/// Whether `a` and `b`, `d` apart, are one value to their last bits.
#[inline]
fn one_value(d: f64, a: f64, b: f64) -> bool {
    resolved(d, a, b) == 0.0
}

/// Whether `v` is one a sum of weights or squares can be: finite, at least 0.
#[inline]
fn sum(v: f64) -> bool {
    v >= 0.0 && v.is_finite()
}

/// Whether a row of weight `w` is one to learn: a weight above 0, and finite.
#[inline]
fn teaches(w: f64) -> bool {
    w > 0.0 && w.is_finite()
}

/// Kish's count `W²/Q`; 0 where nothing is held, or where `Q` or `W²` is out of
/// the normal doubles and with it the count's digits.
#[inline]
fn kish(w: f64, q: f64) -> f64 {
    let w2 = w * w;
    if q < f64::MIN_POSITIVE || w2 > f64::MAX {
        return 0.0;
    }
    w2 / q
}

/// Whether the majority vote's candidate, of net weight `g`, holds over half
/// of the weight `w`.
#[inline]
fn still(g: f64, w: f64) -> bool {
    g > 0.5 * w
}

/// Boyer and Moore's vote: the value `x` of weight `w` for the candidate `u`
/// of net weight `g`, which it is to its last bits, or against it.
#[inline]
fn vote(u: &mut f64, g: &mut f64, x: f64, w: f64) {
    if one_value(difference(x, *u), x, *u) {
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

/// `L²/d²` of a far distance, `d2` the square of `d` as [`square`] reads it.
/// Where that is not `d²` the ratio is taken before it is squared.
#[inline]
fn factor(d: f64, d2: f64, l2: f64) -> f64 {
    if d2 < f64::MAX {
        l2 / d2
    } else {
        let r = l2.sqrt() / d.abs();
        r * r
    }
}

#[cfg(test)]
mod tests;
