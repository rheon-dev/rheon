//! Stochastic Gradient Trees (`SgtClassifier` and `SgtRegressor`, Gouk,
//! Pfahringer and Frank 2019; Mastelini and de Carvalho 2021): incremental
//! second-order gradient trees that directly minimize a twice-differentiable
//! loss via Newton leaf updates, bounded dynamic quantization observers, exact
//! Chan-Pébay prefix/suffix variance-covariance evaluation, one-sided
//! `F(1, n - 1)` tests, and strict per-group packed byte caps.
//!
//! ## Second-order split and update equations
//!
//! At a leaf holding raw score `f_hat`, each arriving observation yields exact
//! first and second loss derivatives `(g, h)`:
//! - Squared error (`SgtRegressor`): `g = f_hat - y`, `h = 1`.
//! - Binary log-loss (`SgtClassifier`, `C = 2`): `p = sigmoid(f_hat)`,
//!   `g = p - y`, `h = p (1 - p)`.
//! - Softmax cross-entropy (`SgtClassifier`, `C > 2`): `C` per-class logit
//!   trees with `p_c = softmax(f)_c`, `g_c = p_c - 1[c = y]`,
//!   `h_c = p_c (1 - p_c)`.
//!
//! A set of rows is summed up by its weight `W`, the sum of the squared weights
//! `W2`, the weighted means of `g` and `h`, and, for the variance of a mean, the
//! means, variances and covariance of `g` and `h` under the weights `w^2`. Its regularized
//! Newton step is `v = -mean_g / (mean_h + lambda_value)`, and moving its
//! score from a step `u` to a step `v` changes the second-order loss of a
//! row, on average, by
//! ```text
//! dL(v, u) = (v - u) mean_g + (v^2 - u^2) mean_h / 2
//! ```
//! An attempt decides between three acts, each held against the one it would
//! replace: a split against the leaf's own step `v0`, and that step against
//! leaving the leaf as it is.
//! ```text
//! split:  the cut of least dL = sum_j (W_j / W) dL(v_j, v0),
//!         if dL + 2 gamma / n < 0 and both its F-tests pass at delta / cuts
//! step:   else v0, if its F-test passes at delta
//! ```
//! The test is of the loss's slope along the change, at its start: a row's
//! `d = (v_j - u)(g + u h)`, whose mean is below 0 where the change lowers the
//! loss, against the variance of that mean,
//! ```text
//! F = mean_d^2 / Var(mean_d)    on (1, n - 1),    n = W^2 / W2
//! Var(mean_d) = sum_i w_i^2 (d_i - mean_d)^2 / (W^2 (1 - 1 / n))
//! ```
//! over the rows of every side, which at unit weights is `var(d) / n`. For the
//! leaf's step it is the `t` test that the mean gradient is 0; for a cut under
//! squared error, that its sides' mean gradients are equal.
//!
//! Each row brings its own squared deviation at its own `w^2`, so the variance
//! is right whether heavier rows are noisier, quieter or neither. The scatter
//! under `w`, times `W2 / W`, is right only for the last. The degrees of
//! freedom are Kish's: over 200 rows of log-normal and of two-valued weights
//! this rejects 0.3 to 2.2 times as often as its level says, from 1e-2 to 1e-5,
//! and under Gaussian noise 0.15 to 3.5 times at the defaults' 1e-7 over 124
//! cuts.
//! Counting them on the squared weights, `W2^2 / sum w^4`, is too strict by a
//! factor that grows into the tail, 6 and more at 1e-5.
//!
//! Those figures need rows that show their noise. A side of few rows that
//! happen to be alike shows none, and `F` is then about its number of rows: of
//! 54 rows at a 10% share none is of the rare class once in 300 times, and `p`
//! is 4e-11. So a cut must pass a second test, that its sides are of one law.
//! Over `r = g + u h` and `a_j = v_j - u`, with `k = 2` sides,
//! ```text
//! F = mean_d^2 / (s^2 sum_j W2_j a_j^2 / W^2)    on (1, n - k)
//! s^2 = sum_j sum_{i in j} w_i^2 (r_i - mean_j r)^2 / (W2 (1 - k / n))
//! ```
//! the square of the two-sample `t` of equal variances at unit weights and one
//! Hessian. It charges the few rows with the many's scatter. Alone it is as
//! wrong the other way, where the few are the noisier, and there the first test
//! stands: a cut needs the larger of the two `p` under its level.
//!
//! A step has no second side to borrow a scatter from, so the first test is
//! all it has, and a leaf whose rows are so far alike passes it. That moves the
//! leaf to near those rows' mean, and later rows move it back.
//!
//! `delta` is the level of one attempt, and a leaf makes one every
//! `grace_period`. A split needs rows on both sides: on the smaller side `F` is
//! at most about the number of rows there, however clean the cut, so at the
//! defaults (`F` near 40 for `delta` over a hundred cuts) it takes about 40.
//!
//! ## What a leaf keeps through its own step
//!
//! A step moves every row's gradient, and the evidence for a cut is a
//! difference between sides, which a step of the whole leaf leaves alone. So
//! the bins stay and are read at the new value:
//! ```text
//! squared error:  g += v                  exact
//! two classes:    g += p' - p, h = p'(1 - p')    exact: a leaf's rows share p
//! softmax:        g += v h, h held        exact in the second-order loss
//! ```
//! Under softmax a held row's gradient is off its own by `O(V^2)`, `V` the
//! leaf's travel since the row came, and what the other classes' trees have
//! moved since is not followed. The leaf's own statistics start again, since those rows have been spent on the
//! step, and a cut is scored on the bins' total.
//!
//! That holds while the rows are of one law. Before a step, the rows since the
//! last attempt are compared with the leaf's earlier ones, by Welch's test and
//! by that of equal variances; if their mean gradients differ at `delta` in
//! both, the bins start again too. Welch's alone reads a newest block without a
//! rare class as a change, 13% of blocks of 200 rows at a 1% share. Without the
//! comparison a leaf whose law has moved weighs its cuts against rows of the old one.
//!
//! Where a leaf's rows have one Hessian (squared error, two classes) a bin
//! holds no moments of it, 56 bytes against softmax's 104.
//!
//! ## Where a leaf is certain
//!
//! The Hessian `p (1 - p)` of a certain class is next to 0, and then 0. Without
//! a `lambda_value` to hold it, the Newton step of the rows the leaf is wrong on
//! is past any score the loss has a shape at. The step then goes by the least
//! curvature that bounds the loss from the rows' margins, which does not raise
//! it ([`RowHessian`], [`GradHessStats::curvature`]). A step that leads a row
//! away from a margin of 0 asks no more than its Hessian, so what the rows ask
//! turns on the way the step goes, which only the whole set of rows tells.
//! Under softmax a leaf and each bin hold what their rows ask of a step up and
//! of one down. Of two classes the leaf's score tells both. At a `lambda_value`
//! of 0.05 or more for two classes, and 0.11 for more, no step needs it.
//!
//! **Where this leaves the paper.** Gouk et al. and their code compare a
//! split's `dL(v_j, 0)` with the leaf's `dL(v0, 0)` and then test the lower of
//! the two against 0. A split contains the leaf's own step, so once the leaf's
//! offset from its rows' mean is significant that test passes for a cut that
//! adds nothing. They test `dL` itself, whose mean at a fitted step is half the
//! slope's: a cut must then stand at twice the `t` that `delta` names. The
//! slope has no such factor. And they start every statistic again at a step.
//!
//! ## Units
//!
//! A weight is an importance. Wherever the paper counts rows (`grace_period`,
//! the split penalty's `n`, the test), Kish's `n = W^2 / W2` of the same rows
//! stands: a leaf's for the penalty and the degrees of freedom, those since
//! its last attempt for the schedule. A constant factor on the weights moves
//! neither.
//!
//! Under squared error the moments are read in units of the leaf's own
//! gradient spread, `sigma^2 = n Var(mean_g)`: `dL / sigma^2` is the
//! change of a Gaussian's log-loss, a pure number as the classifier's is, so
//! `gamma` costs both the same, and a factor on the target cancels.
//! `lambda_value` meets `mean_h`, which is 1 for squared error whatever the
//! target's unit. The regressor's root predicts its rows' weighted mean until
//! it splits (`init_pred` left out), so a shift of the target moves every
//! prediction by the shift and no split.
//!
//! **Math library.** Calls `libm::tanh` for a certain row's Hessian, since it
//! accumulates over a leaf's rows and decides discrete outcomes: which cut
//! splits a leaf, and whether its step's test passes.

use serde::{Deserialize, Serialize};

use crate::clock_span::check_max_state_bytes;
use crate::hoeffding_tree_regressor::qo::{
    DEFAULT_RADIUS_SPAN_SD, KISH_SCHEDULE_SLACK, TargetVar, abs_diff_finite, kish_n, pow2_floor,
    pow2_nearest, reliability_var, safe_radius_floor, slot_index, weighted_quantile_scale,
};
use crate::model::check_min_weight;
use crate::special::f_sf;

pub mod classifier;
mod columns;
pub mod regressor;

use classifier::sigmoid;
pub use classifier::{SgtClassifier, SgtClassifierCfg};
pub use regressor::{SgtRegressor, SgtRegressorCfg};

/// Packed tree header bytes (`labeled_weight`, `n_splits`, `n_node_updates`,
/// `root`).
pub(crate) const SGT_TREE_HEADER_BYTES: u64 = 32;
/// Packed branch bytes (`feature: u32`, `threshold: f64`, `left: i32`, `right: i32`).
pub(crate) const SGT_BRANCH_BYTES: u64 = 20;
/// Packed fixed leaf bytes (`prediction`, two `GradHessStats` of 72 B,
/// `depth: u16`, `active: bool` -> 155 B) where the leaf's rows have one
/// Hessian, which is then their `up` and `down` too.
const SGT_LEAF_FIXED_BYTES: u64 = 155;
/// What `up` and `down` of its two `GradHessStats` add to a softmax leaf.
const SGT_LEAF_BOUND_BYTES: u64 = 32;
/// Packed header bytes per feature dynamic QO observer (`radius: f64` +
/// `TargetVar` 24 B + `len: u16` -> 34 B).
pub(crate) const SGT_OBS_HEADER_BYTES: u64 = 34;
/// Packed bytes per dynamic QO bin beside its moments (`idx: i64`,
/// `x_mean: f64`): 56 B a bin with [`GradStats`], 104 B with [`GradHessStats`].
const SGT_SLOT_FIXED_BYTES: u64 = 16;
/// Default effective depth ceiling when `max_depth` is `None`.
pub(crate) const DEFAULT_MAX_DEPTH: usize = u16::MAX as usize;
/// Lower floor on adapted child quantization radii under explicit fixed `radius`
/// to avoid `x / radius` saturating on near-constant features.
const MIN_ADAPTED_RADIUS: f64 = 1e-12;
/// Relative slack a later cut must win by. Two features that cut a leaf's rows
/// alike tie exactly; without the slack the weights' rounding would choose
/// between them, and a constant factor on the weights could change the feature.
const CUT_TIE_SLACK: f64 = 1.0 - 1e-9;
/// A gradient spread of no more than this many units in the last place of the
/// score is the rounding of a constant. Bins moved with the leaf's value hold
/// the same gradient rounded another way, which no cut may be read from.
const SPREAD_ULPS: f64 = 32.0;

/// Packed structural bytes of one SGT tree (excluding active feature
/// observers, including per-leaf `radii` vector of length `k`). `hessians` as
/// in [`sgt_obs_reserve`].
pub fn sgt_tree_struct_bytes(
    n_features: usize,
    n_leaves: usize,
    n_branches: usize,
    hessians: bool,
) -> u64 {
    let fixed = SGT_LEAF_FIXED_BYTES + if hessians { SGT_LEAF_BOUND_BYTES } else { 0 };
    let leaf_b = fixed.saturating_add(8u64.saturating_mul(n_features as u64));
    SGT_TREE_HEADER_BYTES
        .saturating_add(SGT_BRANCH_BYTES.saturating_mul(n_branches as u64))
        .saturating_add(leaf_b.saturating_mul(n_leaves as u64))
}

/// Packed worst-case observer byte reserve for one active SGT leaf across
/// `n_features` features and `max_bins` bins per feature. `hessians`: each bin
/// holds its rows' Hessian moments too, as under softmax.
pub fn sgt_obs_reserve(n_features: usize, max_bins: usize, hessians: bool) -> u64 {
    let slot = SGT_SLOT_FIXED_BYTES
        + if hessians {
            GradHessStats::BYTES
        } else {
            GradStats::BYTES
        };
    let per_feat = SGT_OBS_HEADER_BYTES.saturating_add(slot.saturating_mul(max_bins as u64));
    per_feat.saturating_mul(n_features as u64)
}

/// Online weighted moments of the gradient and Hessian: the means a step is
/// read from, and, for the variance of such a mean, the first and second
/// moments under the squared weights. The second moments are held as means, so
/// only `n` and `w2` carry the weights' unit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GradHessStats {
    /// Accumulated positive weight `W`.
    pub n: f64,
    /// Sum of the squared weights `W2`.
    pub w2: f64,
    /// Weighted mean gradient.
    pub g_mean: f64,
    /// Weighted mean Hessian.
    pub h_mean: f64,
    /// Mean gradient under the weights `w^2`.
    pub g_mean2: f64,
    /// Mean Hessian under the weights `w^2`.
    pub h_mean2: f64,
    /// Mean squared deviation of the gradient from `g_mean2`, under `w^2`.
    pub g_var2: f64,
    /// Mean squared deviation of the Hessian from `h_mean2`, under `w^2`.
    pub h_var2: f64,
    /// Mean cross deviation of the two, under `w^2`.
    pub gh_cov2: f64,
    /// Weighted mean of what the rows ask of a step up ([`RowHessian`]):
    /// `h_mean` where a row's own Hessian will do.
    pub up: f64,
    /// The same of a step down.
    pub down: f64,
}

/// What a row brings to the curvature of a step: its own Hessian
/// `h = p (1 - p)`, and the least `h + lambda_value` with which no step up,
/// and none down, can raise its log-loss.
///
/// **Why not `h` alone.** `h` is the curvature at the score a step starts
/// from. A certain leaf's is `e^-|m|`, and 0 once `p` rounds to 1, while the
/// slope of the rows it is wrong on is 1: the step `1 / h` is past any score
/// the loss has a shape at, or past the doubles.
///
/// **What is known at any score.** The margin `m` is the score less the log
/// of the other classes' summed exponentials, so that `p = sigmoid(m)`.
/// Toward 0 the curvature grows, and the log-loss lies under every quadratic
/// that touches it at `m` with curvature at least
/// ```text
/// c(m) = tanh(m / 2) / (2 m)
/// ```
/// the least that does so, which touches it again at `-m` (Jaakkola and
/// Jordan 2000; de Leeuw and Lange 2009). It is 1/4 at 0, never below `h`, and
/// falls as `1 / 2|m|`, not as `e^-|m|`: no margin loses it to rounding. Away
/// from 0 the curvature only falls, so `h` itself bounds it.
///
/// So with `b` a row's `h` for a step that moves its margin away from 0 and
/// its `c` for one that moves it toward 0, one tree's step `v` changes the
/// row's loss by at most `g v + b v^2 / 2`. A step `-g / D` does not raise
/// that for any `D` from `q = b / 2` up. The bounds add over rows, so the same
/// holds of a leaf's step by the rows' means ([`GradHessStats::curvature`]),
/// and of a side's of a cut whose bins hold rows taken at the leaf's present
/// score: always with two classes; under a softmax a bin that outlasted a step
/// keeps what its rows asked where they came.
///
/// Under a softmax a row's trees step together, and where two share its slope
/// the margin moves by both steps. The need is then `q = b`, by
/// ```text
/// ln sum_k p_k e^(v_k) - sum_k p_k v_k <= sum_k b_k v_k^2
/// ```
/// for any steps `v_k` of the classes' trees. That is checked by search and
/// met to rounding, not proved; what is proved is that one leaf's step alone
/// does not raise the loss.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RowHessian {
    own: f64,
    up: f64,
    down: f64,
}

impl From<f64> for RowHessian {
    /// A Hessian that serves a step either way.
    #[inline]
    fn from(h: f64) -> Self {
        Self {
            own: h,
            up: h,
            down: h,
        }
    }
}

impl RowHessian {
    /// Of a class of softmax probability `p`, one tree a class. The most `h`
    /// lacks of `c` is 0.10643, at a margin of 3.28: from a `lambda_value` of
    /// 0.11 up no margin is asked for.
    #[inline]
    pub(crate) fn of_class(p: f64, margin: impl FnOnce() -> f64, lambda_value: f64) -> Self {
        let h = p * (1.0 - p);
        if lambda_value >= 0.11 {
            return h.into();
        }
        Self::by_direction(h, p > 0.5, bound_from_margin(margin()))
    }

    /// Of a row of two classes at the score `margin`, which one tree moves.
    /// The most `h` lacks of `c / 2` is 0.04347, at a margin of 4.46.
    #[inline]
    fn of_two_classes(margin: f64, lambda_value: f64) -> Self {
        let p = sigmoid(margin);
        let h = p * (1.0 - p);
        if lambda_value >= 0.05 {
            return h.into();
        }
        let q = Self::by_direction(h, p > 0.5, bound_from_margin(margin));
        Self {
            own: h,
            up: 0.5 * q.up,
            down: 0.5 * q.down,
        }
    }

    #[inline]
    fn by_direction(h: f64, above: bool, c: f64) -> Self {
        let (up, down) = if above { (h, c) } else { (c, h) };
        Self { own: h, up, down }
    }
}

/// [`RowHessian`]'s `c(m)`.
#[inline]
fn bound_from_margin(m: f64) -> f64 {
    let m = m.abs();
    if m < 1e-8 {
        // 0/0 at 0; `1/4 - m^2 / 48` rounds to 1/4 below this.
        0.25
    } else {
        libm::tanh(0.5 * m) / (2.0 * m)
    }
}

/// `a` moved the share `r` of the way to `b`; `a` itself where they are equal.
#[inline]
fn toward(a: f64, b: f64, r: f64) -> f64 {
    let m = a + r * (b - a);
    if m.is_finite() {
        m
    } else {
        // `b - a` alone can leave the doubles' range.
        a * (1.0 - r) + b * r
    }
}

impl GradHessStats {
    /// Update with one observation `(g, h, w)` of positive finite weight `w`
    /// whose square is a normal double.
    #[inline]
    pub fn update(&mut self, g: f64, h: f64, w: f64) {
        self.take(g, h.into(), w);
    }

    /// [`Self::update`], returning the row's share `w / W` of the weight, 0 for
    /// a row refused.
    #[inline]
    fn take(&mut self, g: f64, row: RowHessian, w: f64) -> f64 {
        let h = row.own;
        let sq = w * w;
        let (n, w2) = (self.n + w, self.w2 + sq);
        if !(w > 0.0 && sq >= f64::MIN_POSITIVE && w2.is_finite() && (g + h).is_finite()) {
            return 0.0;
        }
        let r = w / n;
        self.g_mean = toward(self.g_mean, g, r);
        self.h_mean = toward(self.h_mean, h, r);
        self.up = toward(self.up, row.up, r);
        self.down = toward(self.down, row.down, r);
        self.join(g, h, 0.0, 0.0, 0.0, sq / w2);
        self.n = n;
        self.w2 = w2;
        r
    }

    /// Take the second moments of rows that carry the share `r` of the squared
    /// weight: `(1 - r) V + r V_b + r (1 - r) d d'`, `d` between the means.
    #[inline]
    fn join(&mut self, g: f64, h: f64, gv: f64, hv: f64, cov: f64, r: f64) {
        let (dg, dh) = (g - self.g_mean2, h - self.h_mean2);
        let keep = 1.0 - r;
        self.g_mean2 = toward(self.g_mean2, g, r);
        self.h_mean2 = toward(self.h_mean2, h, r);
        self.g_var2 = (keep * (self.g_var2 + r * dg * dg) + r * gv).min(f64::MAX);
        self.h_var2 = (keep * (self.h_var2 + r * dh * dh) + r * hv).min(f64::MAX);
        let c = keep * (self.gh_cov2 + r * dg * dh) + r * cov;
        if c.is_finite() {
            self.gh_cov2 = c;
        }
    }

    /// Combine two disjoint gradient/Hessian summaries, with no subtraction of
    /// one sum from another.
    #[inline]
    pub fn merge(self, b: Self) -> Self {
        if b.n <= 0.0 {
            return self;
        }
        if self.n <= 0.0 {
            return b;
        }
        let (n, w2) = (self.n + b.n, self.w2 + b.w2);
        if !(n.is_finite() && w2.is_finite()) {
            return self;
        }
        let mut m = self;
        let r = b.n / n;
        m.g_mean = toward(self.g_mean, b.g_mean, r);
        m.h_mean = toward(self.h_mean, b.h_mean, r);
        m.up = toward(self.up, b.up, r);
        m.down = toward(self.down, b.down, r);
        m.join(
            b.g_mean2,
            b.h_mean2,
            b.g_var2,
            b.h_var2,
            b.gh_cov2,
            b.w2 / w2,
        );
        m.n = n;
        m.w2 = w2;
        m
    }

    /// The curvature a step up or down is taken at: `mean_h` where that and
    /// `lambda_value` are at least the `q` the rows ask of the direction, and
    /// else the bound's own `2 q`, whose step is to the bound's lowest point. A
    /// step at just over `q` would not raise the loss, but it leaves the rows
    /// as far on the other side: a leaf of two even classes then drifted.
    #[inline]
    fn curvature(&self, up: bool, lambda_value: f64) -> f64 {
        let q = if up { self.up } else { self.down };
        if self.h_mean + lambda_value >= q {
            self.h_mean
        } else {
            2.0 * q
        }
    }

    /// Regularized Newton shift `-mean_g / (h + lambda_value)`, `h` the mean
    /// Hessian or, where a step by it could raise the rows' log-loss,
    /// [`Self::curvature`]'s.
    #[inline]
    pub fn delta_pred(&self, lambda_value: f64) -> f64 {
        let h = self.curvature(self.g_mean < 0.0, lambda_value);
        let denom = h.max(0.0) + lambda_value + f64::MIN_POSITIVE;
        let d = -self.g_mean / denom;
        if d.is_finite() { d } else { 0.0 }
    }

    /// Kish's effective number of rows `W^2 / W2`.
    #[inline]
    pub fn kish_n(&self) -> f64 {
        kish_n(self.n, self.w2)
    }

    /// Variance of the gradient, `n` times that of its weighted mean:
    /// `sum w^2 (g - mean_g)^2 / (W2 (1 - 1 / n))`, which is `S_g / (W - 1)` at
    /// unit weights; `0.0` on one effective row.
    #[inline]
    pub fn g_var(&self) -> f64 {
        let n = self.kish_n();
        if n > 1.0 {
            let d = self.g_mean2 - self.g_mean;
            ((self.g_var2 + d * d) / (1.0 - 1.0 / n)).min(f64::MAX)
        } else {
            0.0
        }
    }

    /// The moments with every gradient `g` read as `(g - shift) * unit`.
    #[inline]
    fn read_in(&self, shift: f64, unit: f64) -> Self {
        Self {
            g_mean: (self.g_mean - shift) * unit,
            g_mean2: (self.g_mean2 - shift) * unit,
            g_var2: self.g_var2 * unit * unit,
            gh_cov2: self.gh_cov2 * unit,
            ..*self
        }
    }

    /// Whether the rows of `self` and of `b` differ in their mean gradient, by
    /// two tests at `level` that must agree: Welch's, each mean's variance and
    /// degrees of freedom as [`Self::slope_f`] has them, and that of two
    /// samples of one law ([`Self::one_law_var`]). Either alone reads chance as
    /// a change: Welch's where the fewer rows happen to be alike, the other
    /// where the fewer rows are the noisier. `false` where either is one
    /// effective row.
    fn differs(&self, b: &Self, level: f64) -> bool {
        let (na, nb) = (self.kish_n(), b.kish_n());
        if !(na > 1.0 && nb > 1.0) {
            return false;
        }
        let (va, vb) = (self.g_var() / na, b.g_var() / nb);
        let se = (va + vb).sqrt();
        let t = (self.g_mean - b.g_mean) / se;
        // Shares of the variance: the variances' squares can leave the range.
        let (sa, sb) = (va / (va + vb), vb / (va + vb));
        let df = 1.0 / (sa * sa / (na - 1.0) + sb * sb / (nb - 1.0));
        if se.is_nan() || se <= 0.0 {
            return self.g_mean != b.g_mean;
        }
        if f_sf(t * t, 1.0, df) >= level {
            return false;
        }
        let (n, var) = Self::one_law_var(&[*self, *b], 0.0);
        let t = (self.g_mean - b.g_mean) / (var * (1.0 / na + 1.0 / nb)).sqrt();
        f_sf(t * t, 1.0, n - 2.0) < level
    }

    /// Mean of `(r - mean_r)^2` under the squared weights, `r = g + u h` and
    /// `mean_r` its weighted mean.
    #[inline]
    fn scatter_at(&self, u: f64) -> f64 {
        let var = self.g_var2 + u * (2.0 * self.gh_cov2 + u * self.h_var2);
        let d = (self.g_mean2 - self.g_mean) + u * (self.h_mean2 - self.h_mean);
        var.max(0.0) + d * d
    }

    /// Variance of `r = g + u h` over disjoint sides `k` whose rows have one
    /// law, each about its own side's mean, and Kish's `n` of them all:
    /// `sum w^2 (r - mean_j)^2 / (W2 (1 - k / n))`, the pooled variance on
    /// `n - k` degrees of freedom at unit weights. Infinite unless `n > k`.
    fn one_law_var(sides: &[Self], u: f64) -> (f64, f64) {
        let (mut w, mut w2, mut var, mut k) = (0.0, 0.0, 0.0, 0.0);
        for s in sides.iter().filter(|s| s.n > 0.0) {
            w += s.n;
            w2 += s.w2;
            k += 1.0;
            var += (s.scatter_at(u) - var) * (s.w2 / w2);
        }
        let n = kish_n(w, w2);
        let var = if n > k {
            var / (1.0 - k / n)
        } else {
            f64::INFINITY
        };
        (n, var)
    }

    /// `F` of the mean slope `mean` of a cut ([`Self::slope_f`]) were its sides
    /// of one law, on `(1, n - k)` degrees of freedom: over `a_j = v_j - u`,
    /// `mean^2 / (var sum W2_j a_j^2 / W^2)`, `var` [`Self::one_law_var`]'s.
    /// With one Hessian it is the square of the two-sample `t` of the sides'
    /// gradients, whatever `lambda_value`.
    fn one_law_f(sides: &[(Self, f64); 2], u: f64, mean: f64) -> (f64, f64) {
        let (n, var) = Self::one_law_var(&sides.map(|s| s.0), u);
        let w: f64 = sides.iter().map(|s| s.0.n).sum();
        let a2: f64 = sides
            .iter()
            .map(|(s, v)| (v - u).powi(2) * (s.w2 / w))
            .sum();
        let t = mean / (var * (a2 / w)).sqrt();
        (n - 2.0, t * t)
    }

    /// Mean change of a row's second-order loss from the step `u` to the step
    /// `v`: `(v - u) mean_g + (h_v v^2 - h_u u^2) / 2`, `h_v` and `h_u` the
    /// curvatures a step their way is taken at ([`Self::curvature`]): a side of
    /// a cut may step against its leaf.
    #[inline]
    pub fn loss_change(&self, v: f64, u: f64, lambda_value: f64) -> f64 {
        let a = v - u;
        let (hv, hu) = (
            self.curvature(v > 0.0, lambda_value),
            self.curvature(u > 0.0, lambda_value),
        );
        if hv == hu {
            a * self.g_mean + 0.5 * a * (v + u) * hv
        } else {
            a * self.g_mean + 0.5 * (hv * v * v - hu * u * u)
        }
    }

    /// Weighted mean of `d = (v - u)(g + u h)`, the slope at `u` of a row's
    /// loss along the change to `v`.
    #[inline]
    fn slope(&self, v: f64, u: f64) -> f64 {
        (v - u) * (self.g_mean + u * self.h_mean)
    }

    /// Mean of `(d - about)^2` under the squared weights.
    #[inline]
    fn slope_scatter(&self, v: f64, u: f64, about: f64) -> f64 {
        let a = v - u;
        let var = self.g_var2 + u * (2.0 * self.gh_cov2 + u * self.h_var2);
        let d = a * (self.g_mean2 + u * self.h_mean2) - about;
        a * a * var.max(0.0) + d * d
    }

    /// Mean slope of the loss along the change from the step `u` to each
    /// side's own step, over disjoint sides, and its `F` statistic
    /// `mean^2 / Var(mean)` on `(1, n - 1)` degrees of freedom: `(mean, F)`,
    /// with `F` infinite where the slope does not vary, or `None` on one
    /// effective row.
    pub fn slope_f(sides: &[(Self, f64)], u: f64) -> Option<(f64, f64)> {
        let (mut w, mut w2, mut mean) = (0.0, 0.0, 0.0);
        for (side, v) in sides.iter().filter(|(s, _)| s.n > 0.0) {
            w += side.n;
            w2 += side.w2;
            mean += (side.slope(*v, u) - mean) * (side.n / w);
        }
        let n = kish_n(w, w2);
        // Not `n <= 1.0`: a NaN is refused too.
        if !(n > 1.0 && mean.is_finite()) {
            return None;
        }
        // Every row's own `w^2 (d - mean)^2`: right whatever its weight says of
        // its noise, and a few heavy rows alike count as few.
        let mut var = 0.0;
        for (side, v) in sides.iter().filter(|(s, _)| s.n > 0.0) {
            var += side.slope_scatter(*v, u, mean) * (side.w2 / w);
        }
        let var = var / (w * (1.0 - 1.0 / n));
        if var.is_nan() {
            return None;
        }
        let f = if var > 0.0 {
            // By the root: `mean^2` alone can leave the doubles' range.
            let t = mean / var.sqrt();
            t * t
        } else {
            f64::INFINITY
        };
        Some((mean, f))
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        [self.n, self.w2, self.g_var2, self.h_var2]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            && [
                self.g_mean,
                self.h_mean,
                self.g_mean2,
                self.h_mean2,
                self.gh_cov2,
                self.up,
                self.down,
            ]
            .iter()
            .all(|v| v.is_finite())
            && (self.n > 0.0) == (self.w2 > 0.0)
    }
}

/// How the gradients of a leaf's rows move with its score.
#[derive(Debug, Clone, Copy)]
struct ScoreMove {
    /// The change of the score.
    v: f64,
    /// The change of every row's gradient, where the rows have one Hessian.
    g: f64,
}

/// What a bin holds of its rows' gradients.
trait BinStats: Copy + Default {
    /// Packed bytes.
    const BYTES: u64;
    /// Take one row, returning its share of the weight (0 for one refused).
    fn take(&mut self, g: f64, h: RowHessian, w: f64) -> f64;
    /// Combine two disjoint summaries, with no subtraction.
    fn merge(self, b: Self) -> Self;
    /// The moments of the same rows once their score has moved.
    fn moved(&mut self, by: ScoreMove);
    /// Every moment, `h` that of the rows of a leaf whose rows have one.
    fn full(self, h: RowHessian) -> GradHessStats;
    /// Accumulated weight.
    fn weight(&self) -> f64;
    /// Whether a restored summary is sound.
    fn is_valid(&self) -> bool;
}

impl BinStats for GradHessStats {
    const BYTES: u64 = 88;
    #[inline]
    fn take(&mut self, g: f64, h: RowHessian, w: f64) -> f64 {
        self.take(g, h, w)
    }
    #[inline]
    fn merge(self, b: Self) -> Self {
        self.merge(b)
    }
    /// `g + v h`, each row's own Hessian held: exact for the second-order loss
    /// the tree steps on, and off the log-loss's own gradient by `O(V^2)`, `V`
    /// the leaf's travel since the row came.
    #[inline]
    fn moved(&mut self, by: ScoreMove) {
        let v = by.v;
        self.g_mean += v * self.h_mean;
        self.g_mean2 += v * self.h_mean2;
        self.g_var2 = (self.g_var2 + v * (2.0 * self.gh_cov2 + v * self.h_var2)).max(0.0);
        self.gh_cov2 += v * self.h_var2;
    }
    #[inline]
    fn full(self, _h: RowHessian) -> GradHessStats {
        self
    }
    #[inline]
    fn weight(&self) -> f64 {
        self.n
    }
    fn is_valid(&self) -> bool {
        self.is_valid()
    }
}

/// The gradient's part of [`GradHessStats`], for the bins of a leaf whose rows
/// have one Hessian: 1 under squared error, `p (1 - p)` of two classes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct GradStats {
    n: f64,
    w2: f64,
    g_mean: f64,
    g_mean2: f64,
    g_var2: f64,
}

impl GradStats {
    #[inline]
    fn join(&mut self, g: f64, gv: f64, r: f64) {
        let d = g - self.g_mean2;
        self.g_mean2 = toward(self.g_mean2, g, r);
        self.g_var2 = ((1.0 - r) * (self.g_var2 + r * d * d) + r * gv).min(f64::MAX);
    }
}

impl BinStats for GradStats {
    const BYTES: u64 = 40;
    #[inline]
    fn take(&mut self, g: f64, _h: RowHessian, w: f64) -> f64 {
        let sq = w * w;
        let (n, w2) = (self.n + w, self.w2 + sq);
        if !(w > 0.0 && sq >= f64::MIN_POSITIVE && w2.is_finite() && g.is_finite()) {
            return 0.0;
        }
        let r = w / n;
        self.g_mean = toward(self.g_mean, g, r);
        self.join(g, 0.0, sq / w2);
        self.n = n;
        self.w2 = w2;
        r
    }
    #[inline]
    fn merge(self, b: Self) -> Self {
        if b.n <= 0.0 {
            return self;
        }
        if self.n <= 0.0 {
            return b;
        }
        let (n, w2) = (self.n + b.n, self.w2 + b.w2);
        if !(n.is_finite() && w2.is_finite()) {
            return self;
        }
        let mut m = self;
        m.g_mean = toward(self.g_mean, b.g_mean, b.n / n);
        m.join(b.g_mean2, b.g_var2, b.w2 / w2);
        m.n = n;
        m.w2 = w2;
        m
    }
    /// Every gradient moves alike, so the spread stays: exact.
    #[inline]
    fn moved(&mut self, by: ScoreMove) {
        self.g_mean += by.g;
        self.g_mean2 += by.g;
    }
    #[inline]
    fn full(self, h: RowHessian) -> GradHessStats {
        GradHessStats {
            n: self.n,
            w2: self.w2,
            g_mean: self.g_mean,
            h_mean: h.own,
            g_mean2: self.g_mean2,
            h_mean2: h.own,
            g_var2: self.g_var2,
            h_var2: 0.0,
            gh_cov2: 0.0,
            up: h.up,
            down: h.down,
        }
    }
    #[inline]
    fn weight(&self) -> f64 {
        self.n
    }
    fn is_valid(&self) -> bool {
        self.full(0.0.into()).is_valid()
    }
}

/// One quantization bucket for a single feature inside an active SGT leaf.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SgtQoSlot<M> {
    idx: i64,
    x_mean: f64,
    gh: M,
}

impl<M: BinStats> SgtQoSlot<M> {
    #[inline]
    fn update(&mut self, x: f64, g: f64, h: RowHessian, w: f64) {
        let r = self.gh.take(g, h, w);
        self.x_mean = toward(self.x_mean, x, r);
    }

    #[inline]
    fn merge(self, b: Self) -> Self {
        let n_a = self.gh.weight();
        let n_b = b.gh.weight();
        let n = n_a + n_b;
        let x_mean = if n > 0.0 && n.is_finite() {
            let raw = (n_a * self.x_mean + n_b * b.x_mean) / n;
            if raw.is_finite() {
                raw
            } else {
                (n_a / n) * self.x_mean + (n_b / n) * b.x_mean
            }
        } else {
            self.x_mean
        };
        Self {
            idx: self.idx,
            x_mean,
            gh: self.gh.merge(b.gh),
        }
    }
}

fn merge_adjacent_sgt_slots<M: BinStats>(slots: &mut Vec<SgtQoSlot<M>>) {
    if slots.len() < 2 {
        return;
    }
    let mut write = 0usize;
    for read in 1..slots.len() {
        let cur = slots[read];
        if cur.idx == slots[write].idx {
            slots[write] = slots[write].merge(cur);
        } else {
            write += 1;
            slots[write] = cur;
        }
    }
    slots.truncate(write + 1);
}

fn sgt_slots_x_scale<M: BinStats>(slots: &[SgtQoSlot<M>]) -> Option<f64> {
    weighted_quantile_scale(slots, |s| s.x_mean, |s| s.gh.weight())
}

#[inline]
fn sgt_new_slot<M: BinStats>(idx: i64, x: f64, g: f64, h: RowHessian, w: f64) -> SgtQoSlot<M> {
    let mut gh = M::default();
    gh.take(g, h, w);
    SgtQoSlot { idx, x_mean: x, gh }
}

/// Best candidate binary split evaluated by one feature's [`SgtQoObserver`],
/// in the units [`GradHessStats::read_in`] put the moments in.
#[derive(Debug, Clone, Copy)]
struct SgtSplitCandidate {
    /// Mean loss change from the leaf's own step to the sides' (lower is
    /// better).
    loss_change: f64,
    /// Threshold `x_f <= threshold` (left) vs `x_f > threshold` (right).
    threshold: f64,
    /// Left child's rows and regularized Newton step.
    left: (GradHessStats, f64),
    /// Right child's rows and regularized Newton step.
    right: (GradHessStats, f64),
    /// Slot partition index (`slots[..split_pos]` left, `slots[split_pos..]` right).
    split_pos: usize,
}

/// Bounded dynamic quantization observer for one feature inside an SGT leaf.
#[derive(Debug, Clone, PartialEq)]
struct SgtQoObserver<M> {
    radius: f64,
    feat_stats: TargetVar,
    slots: Vec<SgtQoSlot<M>>,
    /// `true` while awaiting the leaf's first split/update attempt under
    /// adaptive root sizing (`radius == 0.0`: exact-points phase; `radius > 0`:
    /// dyadic provisional grid).
    provisional: bool,
}

impl<M: BinStats> SgtQoObserver<M> {
    fn new(radius: f64) -> Self {
        if radius.is_finite() && radius > 0.0 {
            Self {
                radius,
                feat_stats: TargetVar::default(),
                slots: Vec::new(),
                provisional: false,
            }
        } else {
            Self {
                radius: 0.0,
                feat_stats: TargetVar::default(),
                slots: Vec::new(),
                provisional: true,
            }
        }
    }

    #[inline]
    fn merge_nearest(&mut self, pos: usize, idx: i64, x: f64, g: f64, h: RowHessian, w: f64) {
        let target = match (pos.checked_sub(1), (pos < self.slots.len()).then_some(pos)) {
            (Some(lo), Some(hi)) => {
                let d_lo = self.slots[lo].idx.abs_diff(idx);
                let d_hi = self.slots[hi].idx.abs_diff(idx);
                if d_lo <= d_hi { lo } else { hi }
            }
            (Some(lo), None) => lo,
            (None, Some(hi)) => hi,
            (None, None) => return,
        };
        self.slots[target].update(x, g, h, w);
    }

    fn update(&mut self, x: f64, g: f64, h: RowHessian, w: f64, max_bins: usize) {
        self.feat_stats.update(x, w);
        if self.provisional {
            self.update_provisional(x, g, h, w, max_bins);
            return;
        }
        let idx = slot_index(x, self.radius);
        let pos = self.slots.partition_point(|s| s.idx < idx);
        if let Some(slot) = self.slots.get_mut(pos)
            && slot.idx == idx
        {
            slot.update(x, g, h, w);
            return;
        }
        if self.slots.len() >= max_bins {
            self.merge_nearest(pos, idx, x, g, h, w);
            return;
        }
        self.slots.insert(pos, sgt_new_slot(idx, x, g, h, w));
    }

    fn update_provisional(&mut self, x: f64, g: f64, h: RowHessian, w: f64, max_bins: usize) {
        if self.radius == 0.0 {
            let pos = self.slots.partition_point(|s| s.x_mean < x);
            if let Some(slot) = self.slots.get_mut(pos)
                && slot.x_mean == x
            {
                slot.update(x, g, h, w);
                return;
            }
            if self.slots.len() < max_bins {
                self.slots.insert(pos, sgt_new_slot(0, x, g, h, w));
                return;
            }
            self.promote_exact_to_dyadic(pos, x, g, h, w, max_bins);
            return;
        }
        let r_need = safe_radius_floor(x.abs());
        if r_need > self.radius {
            self.coarsen_dyadic_to(r_need);
        }
        let idx = slot_index(x, self.radius);
        let pos = self.slots.partition_point(|s| s.idx < idx);
        if let Some(slot) = self.slots.get_mut(pos)
            && slot.idx == idx
        {
            slot.update(x, g, h, w);
            return;
        }
        if self.slots.len() < max_bins {
            self.slots.insert(pos, sgt_new_slot(idx, x, g, h, w));
            return;
        }
        self.coarsen_dyadic_and_insert(x, g, h, w, max_bins);
    }

    #[cold]
    #[inline(never)]
    fn promote_exact_to_dyadic(
        &mut self,
        pos: usize,
        x: f64,
        g: f64,
        h: RowHessian,
        w: f64,
        max_bins: usize,
    ) {
        let mut all = Vec::with_capacity(self.slots.len() + 1);
        all.extend_from_slice(&self.slots[..pos]);
        all.push(sgt_new_slot(0, x, g, h, w));
        all.extend_from_slice(&self.slots[pos..]);

        let mut min_gap = f64::INFINITY;
        for pair in all.windows(2) {
            let d = abs_diff_finite(pair[0].x_mean, pair[1].x_mean);
            if d > 0.0 && d < min_gap {
                min_gap = d;
            }
        }
        let max_abs = all
            .first()
            .unwrap()
            .x_mean
            .abs()
            .max(all.last().unwrap().x_mean.abs());
        let r_floor = safe_radius_floor(max_abs);
        let mut r = if min_gap.is_finite() && min_gap > 0.0 {
            pow2_floor(min_gap).max(r_floor)
        } else {
            r_floor
        };
        for s in &mut all {
            s.idx = slot_index(s.x_mean, r);
        }
        merge_adjacent_sgt_slots(&mut all);

        while all.len() > max_bins {
            let next_r = r * 2.0;
            if !next_r.is_finite() {
                let mut best_i = 0usize;
                let mut best_d = u64::MAX;
                for i in 0..all.len() - 1 {
                    let d = all[i + 1].idx.abs_diff(all[i].idx);
                    if d < best_d {
                        best_d = d;
                        best_i = i;
                    }
                }
                let merged = all[best_i].merge(all[best_i + 1]);
                all[best_i] = merged;
                all.remove(best_i + 1);
                continue;
            }
            r = next_r;
            for s in &mut all {
                s.idx >>= 1;
            }
            merge_adjacent_sgt_slots(&mut all);
        }
        self.slots = all;
        self.radius = r;
    }

    #[cold]
    #[inline(never)]
    fn coarsen_dyadic_to(&mut self, target_pow2: f64) {
        while self.radius < target_pow2 {
            let next_r = self.radius * 2.0;
            if !next_r.is_finite() {
                break;
            }
            self.radius = next_r;
            for s in &mut self.slots {
                s.idx >>= 1;
            }
            merge_adjacent_sgt_slots(&mut self.slots);
        }
    }

    #[cold]
    #[inline(never)]
    fn coarsen_dyadic_and_insert(
        &mut self,
        x: f64,
        g: f64,
        h: RowHessian,
        w: f64,
        max_bins: usize,
    ) {
        loop {
            let next_r = self.radius * 2.0;
            if !next_r.is_finite() {
                let idx = slot_index(x, self.radius);
                let pos = self.slots.partition_point(|s| s.idx < idx);
                self.merge_nearest(pos, idx, x, g, h, w);
                return;
            }
            self.radius = next_r;
            for s in &mut self.slots {
                s.idx >>= 1;
            }
            merge_adjacent_sgt_slots(&mut self.slots);
            let idx = slot_index(x, self.radius);
            let pos = self.slots.partition_point(|s| s.idx < idx);
            if let Some(slot) = self.slots.get_mut(pos)
                && slot.idx == idx
            {
                slot.update(x, g, h, w);
                return;
            }
            if self.slots.len() < max_bins {
                self.slots.insert(pos, sgt_new_slot(idx, x, g, h, w));
                return;
            }
        }
    }

    fn freeze_if_provisional(&mut self, max_bins: usize, c: f64) {
        if !self.provisional || self.slots.len() < 2 {
            return;
        }
        if self.radius == 0.0 {
            let first_x = self.slots.first().unwrap().x_mean;
            let last_x = self.slots.last().unwrap().x_mean;
            let r_floor = safe_radius_floor(first_x.abs().max(last_x.abs()));
            let mut r = match sgt_slots_x_scale(&self.slots) {
                Some(scale) => {
                    let raw = c * scale;
                    if raw.is_finite() && raw > 0.0 {
                        raw.max(r_floor)
                    } else {
                        (abs_diff_finite(first_x, last_x) / (max_bins as f64)).max(r_floor)
                    }
                }
                None => (abs_diff_finite(first_x, last_x) / (max_bins as f64)).max(r_floor),
            };
            while r > r_floor && slot_index(first_x, r) == slot_index(last_x, r) {
                let half = r * 0.5;
                if !(half >= r_floor && half < r) {
                    break;
                }
                r = half;
            }
            for s in &mut self.slots {
                s.idx = slot_index(s.x_mean, r);
            }
            merge_adjacent_sgt_slots(&mut self.slots);
            self.radius = r;
            self.provisional = false;
            return;
        }
        if let Some(scale) = sgt_slots_x_scale(&self.slots) {
            let target = c * scale;
            if target.is_finite() && target > 0.0 {
                let r_want = pow2_nearest(target);
                while self.radius < r_want {
                    let next_r = self.radius * 2.0;
                    if !next_r.is_finite() {
                        break;
                    }
                    if (self.slots.first().unwrap().idx >> 1)
                        == (self.slots.last().unwrap().idx >> 1)
                    {
                        break;
                    }
                    self.radius = next_r;
                    for s in &mut self.slots {
                        s.idx >>= 1;
                    }
                    merge_adjacent_sgt_slots(&mut self.slots);
                }
            }
        }
        self.provisional = false;
    }

    /// Adaptive child radius `c * scale` computed from weighted quantiles
    /// `(q84 - q16) / 2` of a slice of parent bins (`0.0` when fewer than 2
    /// bins exist or the quantiles coincide, so the child starts provisional).
    fn child_radius_from_slice(slots: &[SgtQoSlot<M>], c: f64) -> f64 {
        let Some(scale) = sgt_slots_x_scale(slots) else {
            return 0.0;
        };
        let first_x = slots.first().unwrap().x_mean;
        let last_x = slots.last().unwrap().x_mean;
        let r_floor = safe_radius_floor(first_x.abs().max(last_x.abs()));
        let raw = c * scale;
        if !(raw.is_finite() && raw > 0.0) {
            return 0.0;
        }
        let mut r = raw.max(r_floor);
        while r > r_floor && slot_index(first_x, r) == slot_index(last_x, r) {
            let half = r * 0.5;
            if !(half >= r_floor && half < r) {
                break;
            }
            r = half;
        }
        r
    }

    /// Adapted quantization radius for child leaves under explicit fixed
    /// `radius` (`std_prop * std(x)` when positive and finite, otherwise keeps
    /// current `radius`), `w2` the squared-weight sum of the leaf's rows.
    #[inline]
    fn child_radius_fixed(&self, std_prop: f64, w2: f64) -> f64 {
        if std_prop > 0.0 {
            let v = reliability_var(&self.feat_stats, w2);
            if v > 0.0 {
                let r = std_prop * v.sqrt();
                if r.is_finite() && r >= MIN_ADAPTED_RADIUS {
                    return r;
                }
            }
        }
        self.radius
    }

    /// Evaluate every midpoint threshold between consecutive sorted bins using
    /// exact prefix/suffix Chan-Pébay merges (no subtraction), each cut's two
    /// sides against the leaf's own step `v0`. Returns the best and the number
    /// of cuts scored. `h`: [`BinStats::full`]'s.
    fn best_split(
        &self,
        h: RowHessian,
        lambda_value: f64,
        read: LeafRead,
        v0: f64,
    ) -> (Option<SgtSplitCandidate>, usize) {
        let m = self.slots.len();
        if m < 2 {
            return (None, 0);
        }
        let of = |s: &SgtQoSlot<M>| s.gh.full(h).read_in(read.shift, read.unit);
        let mut suffix = vec![GradHessStats::default(); m];
        let mut acc = GradHessStats::default();
        for i in (0..m).rev() {
            acc = of(&self.slots[i]).merge(acc);
            suffix[i] = acc;
        }
        let mut best: Option<SgtSplitCandidate> = None;
        let mut scored = 0usize;
        let mut left = of(&self.slots[0]);
        let mut prev_idx = self.slots[0].idx;
        let mut prev_x = self.slots[0].x_mean;

        for (k, (slot, &right)) in self.slots[1..].iter().zip(&suffix[1..]).enumerate() {
            let x = slot.x_mean;
            // Use the exact DynamicQuantizer upper bin boundary `radius * (prev_idx + 1)`
            // whenever the two consecutive slot means lie cleanly on opposite sides of it
            // (matching Mastelini & de Carvalho 2021 without finite-sample mean jitter),
            // falling back to the mean midpoint if `max_bins` merging crossed the edge.
            let edge = self.radius * ((prev_idx as f64) + 1.0);
            let threshold = if edge.is_finite() && prev_x <= edge && edge < x {
                edge
            } else {
                let raw_t = (prev_x + x) * 0.5;
                if raw_t.is_finite() {
                    raw_t
                } else {
                    prev_x * 0.5 + x * 0.5
                }
            };
            if threshold.is_finite() && left.n > 0.0 && right.n > 0.0 {
                let l_delta = left.delta_pred(lambda_value);
                let r_delta = right.delta_pred(lambda_value);
                let share = left.n / (left.n + right.n);
                let loss_change = share * left.loss_change(l_delta, v0, lambda_value)
                    + (1.0 - share) * right.loss_change(r_delta, v0, lambda_value);
                scored += 1;
                if loss_change.is_finite()
                    && best.is_none_or(|b| loss_change * CUT_TIE_SLACK < b.loss_change)
                {
                    best = Some(SgtSplitCandidate {
                        loss_change,
                        threshold,
                        left: (left, l_delta),
                        right: (right, r_delta),
                        split_pos: k + 1,
                    });
                }
            }
            left = left.merge(of(slot));
            prev_idx = slot.idx;
            prev_x = x;
        }
        (best, scored)
    }

    /// The moments of every row the bins hold.
    fn total(&self, h: RowHessian) -> GradHessStats {
        self.slots
            .iter()
            .fold(M::default(), |acc, s| acc.merge(s.gh))
            .full(h)
    }

    #[inline]
    fn bytes(&self) -> u64 {
        SGT_OBS_HEADER_BYTES.saturating_add(
            (SGT_SLOT_FIXED_BYTES + M::BYTES).saturating_mul(self.slots.len() as u64),
        )
    }

    fn is_valid_mode(&self, max_bins: usize, adaptive: bool) -> bool {
        if !self.feat_stats.is_valid() || self.slots.len() > max_bins {
            return false;
        }
        if !adaptive {
            if self.provisional || !(self.radius.is_finite() && self.radius > 0.0) {
                return false;
            }
        } else if self.provisional {
            if self.radius != 0.0
                && !(self.radius.is_finite()
                    && self.radius > 0.0
                    && pow2_floor(self.radius) == self.radius)
            {
                return false;
            }
        } else if !(self.radius.is_finite() && self.radius > 0.0) {
            return false;
        }
        let exact_points = adaptive && self.provisional && self.radius == 0.0;
        let mut prev_idx: Option<i64> = None;
        let mut prev_x: Option<f64> = None;
        for s in &self.slots {
            if !(s.x_mean.is_finite() && s.gh.is_valid() && s.gh.weight() > 0.0) {
                return false;
            }
            if exact_points {
                if s.idx != 0 {
                    return false;
                }
                if let Some(px) = prev_x
                    && s.x_mean <= px
                {
                    return false;
                }
                prev_x = Some(s.x_mean);
            } else {
                if let Some(p) = prev_idx
                    && s.idx <= p
                {
                    return false;
                }
                prev_idx = Some(s.idx);
            }
        }
        true
    }
}

/// How an attempt reads a leaf's gradients, `(g - shift) * unit`.
#[derive(Debug, Clone, Copy)]
struct LeafRead {
    shift: f64,
    unit: f64,
}

/// The loss a tree's gradients are of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SgtLoss {
    /// `(f - y)^2 / 2`, in the target's squared unit.
    Squared,
    /// Log-loss of two classes in a logit, a pure number: a leaf's rows have
    /// one probability, so one Hessian.
    Logistic,
    /// Log-loss of more classes in one class's logit: a row's probability
    /// turns on its leaves in the other trees too.
    Softmax,
}

impl SgtLoss {
    /// Whether a leaf's rows differ in their Hessian, so bins must hold it.
    #[inline]
    pub(crate) fn hessians(self) -> bool {
        self == Self::Softmax
    }

    /// The Hessian every row of a leaf of value `f` has (unused under softmax).
    #[inline]
    fn leaf_hessian(self, f: f64) -> f64 {
        match self {
            Self::Squared | Self::Softmax => 1.0,
            Self::Logistic => {
                let p = sigmoid(f);
                p * (1.0 - p)
            }
        }
    }
}

/// An active leaf's observers, one a feature; none in an inactive leaf.
#[derive(Debug, Clone, PartialEq)]
enum Bins {
    None,
    /// The leaf's rows have one Hessian.
    Grad(Vec<SgtQoObserver<GradStats>>),
    /// Each row has its own.
    GradHess(Vec<SgtQoObserver<GradHessStats>>),
}

impl Bins {
    fn new(radii: &[f64], loss: SgtLoss) -> Self {
        if loss.hessians() {
            Self::GradHess(radii.iter().map(|&r| SgtQoObserver::new(r)).collect())
        } else {
            Self::Grad(radii.iter().map(|&r| SgtQoObserver::new(r)).collect())
        }
    }
}

/// `$e` on the observers `$o` of either kind, `$none` where there are none.
macro_rules! on_bins {
    ($bins:expr, $o:ident => $e:expr, $none:expr) => {
        match $bins {
            Bins::None => $none,
            Bins::Grad($o) => $e,
            Bins::GradHess($o) => $e,
        }
    };
}

/// Parameters controlling a single [`SgtTree`]'s splitting and quantization.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SgtTreeParams {
    pub n_features: usize,
    pub delta: f64,
    pub grace_period: f64,
    /// The root's starting score; `None` (squared error only) has the root
    /// predict its rows' weighted mean until it splits.
    pub init_pred: Option<f64>,
    pub loss: SgtLoss,
    pub max_depth: usize,
    pub lambda_value: f64,
    pub gamma: f64,
    pub radius: Option<f64>,
    pub std_prop: f64,
    pub max_bins: usize,
}

impl SgtTreeParams {
    #[inline]
    fn adaptive_c(self) -> f64 {
        if self.std_prop > 0.0 {
            self.std_prop
        } else {
            DEFAULT_RADIUS_SPAN_SD / (self.max_bins as f64)
        }
    }

    /// What every row of a leaf of value `f` brings to a step (unused under
    /// softmax, whose rows each bring their own).
    #[inline]
    fn row_hessian(self, f: f64) -> RowHessian {
        match self.loss {
            SgtLoss::Logistic => RowHessian::of_two_classes(f, self.lambda_value),
            SgtLoss::Squared | SgtLoss::Softmax => self.loss.leaf_hessian(f).into(),
        }
    }

    /// The moments `s` of rows of a leaf of value `f`, with what they ask of a
    /// step. Of two classes that is one number a direction for all of them,
    /// read from `f`, so no leaf or bin holds it.
    #[inline]
    fn asked(self, s: GradHessStats, f: f64) -> GradHessStats {
        match self.loss {
            SgtLoss::Logistic => {
                let RowHessian { up, down, .. } = self.row_hessian(f);
                GradHessStats { up, down, ..s }
            }
            SgtLoss::Squared | SgtLoss::Softmax => s,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct SgtBranch {
    feature: u32,
    threshold: f64,
    left: i32,
    right: i32,
}

#[derive(Debug, Clone, PartialEq)]
struct SgtLeaf {
    prediction: f64,
    /// The rows since the last attempt.
    since: GradHessStats,
    /// The rows before them, back to the leaf's last own step.
    stats: GradHessStats,
    radii: Vec<f64>,
    observers: Bins,
    depth: u16,
    active: bool,
}

impl SgtLeaf {
    fn new(prediction: f64, depth: u16, radii: Vec<f64>, active: bool, loss: SgtLoss) -> Self {
        let observers = if active {
            Bins::new(&radii, loss)
        } else {
            Bins::None
        };
        Self {
            prediction,
            since: GradHessStats::default(),
            stats: GradHessStats::default(),
            radii,
            observers,
            depth,
            active,
        }
    }

    /// The rows since the leaf's last own step.
    #[inline]
    fn own(&self) -> GradHessStats {
        self.stats.merge(self.since)
    }

    /// The rows a cut is read from: those the bins hold, which outlast a step
    /// of the leaf's own value, or [`Self::own`] where there are no bins.
    fn held(&self, loss: SgtLoss) -> GradHessStats {
        self.held_at(loss.leaf_hessian(self.prediction).into())
    }

    /// [`Self::held`], the Hessian of rows that have one being `h`.
    fn held_at(&self, h: RowHessian) -> GradHessStats {
        let bins = on_bins!(&self.observers, o => o.first().map(|o| o.total(h)), None);
        bins.filter(|b| b.n > 0.0).unwrap_or_else(|| self.own())
    }

    /// Start every statistic again, at bin widths the bins held set.
    fn restart(&mut self, p: SgtTreeParams) {
        if !self.active {
            return;
        }
        let c = p.adaptive_c();
        let w2 = self.held(p.loss).w2;
        on_bins!(&self.observers, o => for (r, obs) in self.radii.iter_mut().zip(o) {
            *r = if p.radius.is_some() {
                obs.child_radius_fixed(p.std_prop, w2)
            } else {
                let next_r = SgtQoObserver::child_radius_from_slice(&obs.slots, c);
                if next_r > 0.0 { next_r } else { obs.radius }
            };
        }, ());
        self.observers = Bins::new(&self.radii, p.loss);
    }

    /// Move the leaf's value to `to` and start its own statistics again. The
    /// bins stay, read at the new value, unless the rows since the last
    /// attempt (`newest`) differ from the leaf's earlier ones (`before`): then
    /// the rows held are of another law, and the bins start again too.
    fn step_to(&mut self, to: f64, before: GradHessStats, newest: GradHessStats, p: SgtTreeParams) {
        if newest.differs(&before, p.delta) {
            self.restart(p);
        } else {
            let by = ScoreMove {
                v: to - self.prediction,
                g: match p.loss {
                    SgtLoss::Logistic => sigmoid(to) - sigmoid(self.prediction),
                    SgtLoss::Squared | SgtLoss::Softmax => to - self.prediction,
                },
            };
            on_bins!(&mut self.observers, o => {
                for s in o.iter_mut().flat_map(|o| &mut o.slots) {
                    s.gh.moved(by);
                }
            }, ());
        }
        self.prediction = to;
        self.stats = GradHessStats::default();
        self.since = GradHessStats::default();
    }

    fn deactivate(&mut self) {
        self.active = false;
        self.observers = Bins::None;
    }

    /// Promise score for cap-enforcement ranking: higher gradient scatter over
    /// the rows the bins hold means higher potential loss reduction from
    /// splitting.
    fn promise(&self, loss: SgtLoss) -> f64 {
        let held = self.held(loss);
        held.n * held.g_var2
    }

    fn obs_bytes(&self) -> u64 {
        on_bins!(&self.observers, o => o.iter().map(SgtQoObserver::bytes).sum(), 0)
    }
}

/// Single incremental Stochastic Gradient Tree (arena of branches and leaves).
///
/// Negative child indices encode leaves (`-(idx + 1)`); non-negative indices
/// encode internal branches (`idx`). Saved as columns (`columns.rs`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "columns::SgtTreeCols")]
pub(crate) struct SgtTree {
    root: i32,
    branches: Vec<SgtBranch>,
    leaves: Vec<SgtLeaf>,
    n_splits: u64,
    n_node_updates: u64,
}

impl Serialize for SgtTree {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        columns::SgtTreeCols::from(self).serialize(s)
    }
}

impl SgtTree {
    pub fn new(p: SgtTreeParams) -> Self {
        let init_r = p.radius.unwrap_or(0.0);
        let radii = vec![init_r; p.n_features];
        Self {
            root: -1,
            branches: Vec::new(),
            leaves: vec![SgtLeaf::new(
                p.init_pred.unwrap_or(0.0),
                0,
                radii,
                true,
                p.loss,
            )],
            n_splits: 0,
            n_node_updates: 0,
        }
    }

    #[inline]
    pub fn n_leaves(&self) -> usize {
        self.leaves.len()
    }

    #[inline]
    pub fn n_branches(&self) -> usize {
        self.branches.len()
    }

    #[inline]
    pub fn n_splits(&self) -> u64 {
        self.n_splits
    }

    #[inline]
    pub fn n_node_updates(&self) -> u64 {
        self.n_node_updates
    }

    #[inline]
    pub fn active_leaves(&self) -> usize {
        self.leaves.iter().filter(|l| l.active).count()
    }

    /// Traverse from root to the matching leaf, returning `(leaf_idx, parent_branch, went_left)`.
    #[inline]
    fn route(&self, x: &[f64]) -> (usize, Option<(usize, bool)>) {
        let mut cur = self.root;
        let mut parent = None;
        while cur >= 0 {
            let bi = cur as usize;
            let b = &self.branches[bi];
            let left = x[b.feature as usize] <= b.threshold;
            parent = Some((bi, left));
            cur = if left { b.left } else { b.right };
        }
        ((-cur - 1) as usize, parent)
    }

    /// Whether the tree is a root that predicts its rows' weighted mean.
    #[inline]
    fn follows_mean(&self, p: SgtTreeParams) -> bool {
        p.init_pred.is_none() && self.branches.is_empty()
    }

    /// Raw score predicted at the leaf covering `x`.
    #[inline]
    pub fn predict_raw(&self, x: &[f64], p: SgtTreeParams) -> f64 {
        let (li, _) = self.route(x);
        let leaf = &self.leaves[li];
        if self.follows_mean(p) {
            // Under squared error `g = prediction - y`, so this is the mean.
            let (stats, since) = (&leaf.stats, &leaf.since);
            let n = stats.n + since.n;
            let g = if n > 0.0 {
                toward(stats.g_mean, since.g_mean, since.n / n)
            } else {
                0.0
            };
            leaf.prediction - g
        } else {
            leaf.prediction
        }
    }

    /// Update the leaf covering `x` with a target `y` under squared error:
    /// `g = prediction - y`, `h = 1`.
    pub fn update_squared(&mut self, x: &[f64], y: f64, w: f64, p: SgtTreeParams, budget: u64) {
        let (li, parent) = self.route(x);
        if self.follows_mean(p) && self.leaves[li].stats.n + self.leaves[li].since.n == 0.0 {
            // The mean is held as a distance from the first target.
            self.leaves[li].prediction = y;
        }
        let g = self.leaves[li].prediction - y;
        if g.is_finite() {
            self.learn_at(li, parent, x, g, 1.0.into(), w, p, budget);
        }
    }

    /// Update the leaf covering `x` with prequential derivatives `(g, h, w)`.
    pub fn update_with_grad_hess(
        &mut self,
        x: &[f64],
        g: f64,
        h: RowHessian,
        w: f64,
        p: SgtTreeParams,
        budget: u64,
    ) {
        let (li, parent) = self.route(x);
        self.learn_at(li, parent, x, g, h, w, p, budget);
    }

    /// Take one row at leaf `li`, and attempt a Newton update or binary split
    /// once the rows since the last attempt reach Kish's `grace_period`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn learn_at(
        &mut self,
        li: usize,
        parent: Option<(usize, bool)>,
        x: &[f64],
        g: f64,
        h: RowHessian,
        w: f64,
        p: SgtTreeParams,
        budget: u64,
    ) {
        let leaf = &mut self.leaves[li];
        leaf.since.take(g, h, w);
        on_bins!(&mut leaf.observers, o => for (obs, &xj) in o.iter_mut().zip(x) {
            obs.update(xj, g, h, w, p.max_bins);
        }, ());
        if leaf.since.kish_n() >= p.grace_period * KISH_SCHEDULE_SLACK {
            self.attempt(li, parent, p, budget);
        }
    }

    /// Split leaf `li`, move its value by its own Newton step, or leave it.
    #[inline(never)]
    fn attempt(&mut self, li: usize, parent: Option<(usize, bool)>, p: SgtTreeParams, budget: u64) {
        // 1. Read the gradients a cut is read from in their own units, and the
        //    step of the leaf as a whole that a cut has to beat.
        let leaf = &mut self.leaves[li];
        let (before, newest) = (leaf.stats, std::mem::take(&mut leaf.since));
        leaf.stats = before.merge(newest);
        let own = p.asked(leaf.stats, leaf.prediction);
        let held = p.asked(
            leaf.held_at(p.row_hessian(leaf.prediction)),
            leaf.prediction,
        );
        let n_held = held.kish_n();
        if n_held <= 1.0 {
            return;
        }
        let scale = match p.loss {
            SgtLoss::Squared => leaf.prediction.abs() + held.g_mean.abs(),
            SgtLoss::Logistic | SgtLoss::Softmax => 1.0,
        };
        let sd = held.g_var().sqrt();
        let varies = sd > SPREAD_ULPS * f64::EPSILON * scale;
        let follows = self.follows_mean(p);
        let shift = if follows { held.g_mean } else { 0.0 };
        let spread = match p.loss {
            SgtLoss::Logistic | SgtLoss::Softmax => 1.0,
            SgtLoss::Squared if varies => sd,
            // A gradient that does not vary has no spread to be read in; its
            // own size serves.
            SgtLoss::Squared => (held.g_mean - shift).abs(),
        };
        let read = LeafRead {
            shift,
            unit: 1.0 / spread,
        };
        if !(spread.is_finite() && read.unit.is_finite()) {
            return;
        }
        let v0 = held
            .read_in(read.shift, read.unit)
            .delta_pred(p.lambda_value);

        // 2. Freeze provisional adaptive root observers, then evaluate binary
        //    feature splits if active and under depth & memory cap. Where no
        //    gradient differs from another, no cut does.
        let adaptive = p.radius.is_none();
        if adaptive && self.leaves[li].active {
            let c = p.adaptive_c();
            let leaf = &mut self.leaves[li];
            on_bins!(&mut leaf.observers, o => for (r, obs) in leaf.radii.iter_mut().zip(o) {
                obs.freeze_if_provisional(p.max_bins, c);
                *r = obs.radius;
            }, ());
        }
        let next_struct = sgt_tree_struct_bytes(
            p.n_features,
            self.leaves.len() + 1,
            self.branches.len() + 1,
            p.loss.hessians(),
        );
        let leaf = &self.leaves[li];
        let can_split = leaf.active
            && varies
            && (leaf.depth as usize) < p.max_depth
            && next_struct <= budget
            && self.leaves.len() < (i32::MAX as usize) - 1
            && self.branches.len() < (i32::MAX as usize) - 1;
        let mut best: Option<(usize, SgtSplitCandidate)> = None;
        let mut cuts = 0usize;
        if can_split {
            let h = p.row_hessian(leaf.prediction);
            on_bins!(&leaf.observers, o => for (fi, obs) in o.iter().enumerate() {
                if adaptive && obs.provisional {
                    continue;
                }
                let (cand, scored) = obs.best_split(h, p.lambda_value, read, v0);
                cuts += scored;
                if let Some(cand) = cand
                    && best.is_none_or(|(_, b)| cand.loss_change * CUT_TIE_SLACK < b.loss_change)
                {
                    best = Some((fi, cand));
                }
            }, ());
        }

        // 3. One-sided F_{1, n - 1} test that a change lowers the loss, a split
        //    held to `delta` over the cuts it was chosen among (Bonferroni) and
        //    asked again as if its two sides were of one law. No degrees of
        //    freedom make a NaN, which passes nothing.
        let passes = |f: f64, df: f64, among: usize| f_sf(f, 1.0, df) * (among as f64) < p.delta;
        let lowers = |sides: &[(GradHessStats, f64)], from: f64, n: f64, among: usize| {
            GradHessStats::slope_f(sides, from)
                .filter(|&(mean, f)| mean < 0.0 && passes(f, n - 1.0, among))
                .map(|(mean, _)| mean)
        };

        // 4. A split if it beats the leaf's own step by more than its cost,
        //    else that step if it beats none.
        let cost = 2.0 * p.gamma / n_held;
        let chosen_split = best.filter(|(_, c)| {
            let sides = [c.left, c.right];
            c.loss_change + cost < 0.0
                && lowers(&sides, v0, n_held, cuts).is_some_and(|mean| {
                    let (df, f) = GradHessStats::one_law_f(&sides, v0, mean);
                    passes(f, df, cuts)
                })
        });

        // 5. Apply the leaf's own step, from its own rows, or the split.
        let Some((feat, cand)) = chosen_split else {
            let here = own.read_in(read.shift, read.unit);
            let v = here.delta_pred(p.lambda_value);
            if !follows && lowers(&[(here, v)], 0.0, own.kish_n(), 1).is_some() {
                let leaf = &mut self.leaves[li];
                let to = leaf.prediction + v * spread;
                let to = if to.is_finite() { to } else { leaf.prediction };
                leaf.step_to(to, before, newest, p);
                self.n_node_updates += 1;
            }
            return;
        };

        let (parent_pred, child_depth, left_radii, right_radii) = {
            let leaf = &self.leaves[li];
            if adaptive {
                let c = p.adaptive_c();
                let mut lr = Vec::with_capacity(p.n_features);
                let mut rr = Vec::with_capacity(p.n_features);
                on_bins!(&leaf.observers, all => for (fi, o) in all.iter().enumerate() {
                    if fi == feat {
                        lr.push(SgtQoObserver::child_radius_from_slice(
                            &o.slots[..cand.split_pos],
                            c,
                        ));
                        rr.push(SgtQoObserver::child_radius_from_slice(
                            &o.slots[cand.split_pos..],
                            c,
                        ));
                    } else {
                        let rc = SgtQoObserver::child_radius_from_slice(&o.slots, c);
                        lr.push(rc);
                        rr.push(rc);
                    }
                }, ());
                (
                    leaf.prediction - shift,
                    leaf.depth.saturating_add(1),
                    lr,
                    rr,
                )
            } else {
                let radii: Vec<f64> = on_bins!(&leaf.observers, o => o
                    .iter()
                    .map(|o| o.child_radius_fixed(p.std_prop, held.w2))
                    .collect(), Vec::new());
                (
                    leaf.prediction - shift,
                    leaf.depth.saturating_add(1),
                    radii.clone(),
                    radii,
                )
            }
        };
        let left_pred = {
            let v = parent_pred + cand.left.1 * spread;
            if v.is_finite() { v } else { parent_pred }
        };
        let right_pred = {
            let v = parent_pred + cand.right.1 * spread;
            if v.is_finite() { v } else { parent_pred }
        };

        let obs_res = sgt_obs_reserve(p.n_features, p.max_bins, p.loss.hessians());
        let child_active = (child_depth as usize) < p.max_depth
            && sgt_tree_struct_bytes(
                p.n_features,
                self.leaves.len() + 1,
                self.branches.len() + 1,
                p.loss.hessians(),
            )
            .saturating_add(obs_res)
                <= budget;

        let right_idx = self.leaves.len();
        self.leaves[li] = SgtLeaf::new(left_pred, child_depth, left_radii, child_active, p.loss);
        self.leaves.push(SgtLeaf::new(
            right_pred,
            child_depth,
            right_radii,
            child_active,
            p.loss,
        ));

        let bi = self.branches.len();
        self.branches.push(SgtBranch {
            feature: feat as u32,
            threshold: cand.threshold,
            left: -((li as i32) + 1),
            right: -((right_idx as i32) + 1),
        });
        match parent {
            None => self.root = bi as i32,
            Some((pbi, true)) => self.branches[pbi].left = bi as i32,
            Some((pbi, false)) => self.branches[pbi].right = bi as i32,
        }
        self.n_splits += 1;
        self.enforce_cap(p, budget);
    }

    /// Deactivate the lowest-promise active leaves until `reserved_bytes <= budget`.
    pub fn enforce_cap(&mut self, p: SgtTreeParams, budget: u64) {
        let sb = sgt_tree_struct_bytes(
            p.n_features,
            self.leaves.len(),
            self.branches.len(),
            p.loss.hessians(),
        );
        let obs_res = sgt_obs_reserve(p.n_features, p.max_bins, p.loss.hessians());
        let max_active = if sb >= budget || obs_res == 0 {
            0usize
        } else {
            ((budget - sb) / obs_res) as usize
        };
        let cur_active = self.active_leaves();
        if cur_active <= max_active {
            return;
        }
        let mut to_drop = cur_active - max_active;
        while to_drop > 0 {
            let worst = self
                .leaves
                .iter()
                .enumerate()
                .filter(|(_, l)| l.active)
                .min_by(|(ia, a), (ib, b)| {
                    a.promise(p.loss)
                        .total_cmp(&b.promise(p.loss))
                        .then_with(|| ia.cmp(ib))
                })
                .map(|(i, _)| i);
            match worst {
                Some(idx) => {
                    self.leaves[idx].deactivate();
                    to_drop -= 1;
                }
                None => break,
            }
        }
    }

    pub fn state_bytes(&self, p: SgtTreeParams) -> u64 {
        let sb = sgt_tree_struct_bytes(
            p.n_features,
            self.leaves.len(),
            self.branches.len(),
            p.loss.hessians(),
        );
        let ob = self
            .leaves
            .iter()
            .fold(0u64, |acc, l| acc.saturating_add(l.obs_bytes()));
        sb.saturating_add(ob)
    }

    pub fn reserved_bytes(&self, p: SgtTreeParams) -> u64 {
        let sb = sgt_tree_struct_bytes(
            p.n_features,
            self.leaves.len(),
            self.branches.len(),
            p.loss.hessians(),
        );
        let obs = sgt_obs_reserve(p.n_features, p.max_bins, p.loss.hessians())
            .saturating_mul(self.active_leaves() as u64);
        sb.saturating_add(obs)
    }

    pub fn has_shape(&self, p: SgtTreeParams) -> bool {
        let nb = self.branches.len();
        let nl = self.leaves.len();
        if nl == 0 || nl != nb + 1 {
            return false;
        }
        let mut seen_b = vec![false; nb];
        let mut seen_l = vec![false; nl];
        let mut stack = vec![(self.root, 0usize)];
        let mut vis_b = 0usize;
        let mut vis_l = 0usize;

        while let Some((node, depth)) = stack.pop() {
            if depth > p.max_depth {
                return false;
            }
            if node >= 0 {
                let bi = node as usize;
                if bi >= nb || seen_b[bi] {
                    return false;
                }
                seen_b[bi] = true;
                vis_b += 1;
                let b = &self.branches[bi];
                if (b.feature as usize) >= p.n_features || !b.threshold.is_finite() {
                    return false;
                }
                stack.push((b.left, depth + 1));
                stack.push((b.right, depth + 1));
            } else {
                let li = (-node - 1) as usize;
                if li >= nl || seen_l[li] {
                    return false;
                }
                seen_l[li] = true;
                vis_l += 1;
                let adaptive = p.radius.is_none();
                let leaf = &self.leaves[li];
                if leaf.depth as usize != depth
                    || !leaf.prediction.is_finite()
                    || !leaf.since.is_valid()
                    || !leaf.stats.is_valid()
                    || leaf.radii.len() != p.n_features
                    || !leaf
                        .radii
                        .iter()
                        .all(|&r| r.is_finite() && if adaptive { r >= 0.0 } else { r > 0.0 })
                {
                    return false;
                }
                let sound = match (&leaf.observers, leaf.active) {
                    (Bins::None, active) => !active,
                    (_, false) => false,
                    (Bins::Grad(o), true) => {
                        !p.loss.hessians()
                            && o.len() == p.n_features
                            && o.iter().all(|o| o.is_valid_mode(p.max_bins, adaptive))
                    }
                    (Bins::GradHess(o), true) => {
                        p.loss.hessians()
                            && o.len() == p.n_features
                            && o.iter().all(|o| o.is_valid_mode(p.max_bins, adaptive))
                    }
                };
                if !sound {
                    return false;
                }
            }
        }
        vis_b == nb && vis_l == nl
    }
}

/// Shared configuration validator for [`SgtClassifierCfg`] and
/// [`SgtRegressorCfg`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_sgt_common(
    k_name: &str,
    n_features: usize,
    delta: f64,
    grace_period: f64,
    init_pred: Option<f64>,
    max_depth: Option<usize>,
    lambda_value: f64,
    gamma: f64,
    radius: Option<f64>,
    std_prop: f64,
    max_bins: usize,
    min_weight: f64,
    max_state_bytes: Option<u64>,
    min_state_bytes: u64,
    cap: u64,
    no: &mut crate::Refusals,
) {
    if n_features == 0 {
        no.refuse(format!(
            "{k_name}: the model needs at least one feature, but it has none. Name at least one \
             column in features."
        ));
    }
    if !(delta.is_finite() && delta > 0.0 && delta < 1.0) {
        no.refuse(format!(
            "{k_name}: delta must be finite, above 0 and below 1, but it is {delta}. Set delta \
             to the split-test significance level, such as 1e-7."
        ));
    }
    if !(grace_period.is_finite() && grace_period > 0.0) {
        no.refuse(format!(
            "{k_name}: grace_period must be finite and above 0, but it is {grace_period}. Set \
             grace_period to the effective number of rows a leaf gathers between split attempts."
        ));
    }
    if let Some(v) = init_pred
        && !v.is_finite()
    {
        no.refuse(format!(
            "{k_name}: init_pred must be finite, but it is {v}. Set init_pred to a \
             finite initial score such as 0.0."
        ));
    }
    if let Some(d) = max_depth
        && d > DEFAULT_MAX_DEPTH
    {
        no.refuse(format!(
            "{k_name}: max_depth may be at most {DEFAULT_MAX_DEPTH}, but it is {d}. Lower \
             max_depth or leave it out."
        ));
    }
    if !(lambda_value.is_finite() && lambda_value >= 0.0) {
        no.refuse(format!(
            "{k_name}: lambda_value must be finite and at least 0, but it is {lambda_value}. Set lambda_value to \
             a non-negative step penalty such as 0.1."
        ));
    }
    if !(gamma.is_finite() && gamma >= 0.0) {
        no.refuse(format!(
            "{k_name}: gamma must be finite and at least 0, but it is {gamma}. Set gamma to a \
             non-negative split penalty such as 1.0."
        ));
    }
    if let Some(r) = radius
        && !(r.is_finite() && r > 0.0)
    {
        no.refuse(format!(
            "{k_name}: radius must be finite and above 0, but it is {r}. Set radius to a positive \
             initial bin width such as 0.5, or leave it out to size each feature's bins \
             automatically."
        ));
    }
    if !(std_prop.is_finite() && std_prop >= 0.0) {
        no.refuse(format!(
            "{k_name}: std_prop must be finite and at least 0, but it is {std_prop}. Set \
             std_prop to a non-negative share of feature standard deviation such as 0.25."
        ));
    }
    if max_bins < 2 {
        no.refuse(format!(
            "{k_name}: max_bins must be at least 2, but it is {max_bins}. Raise max_bins to at \
             least 2."
        ));
    }
    no.take(check_min_weight(k_name, min_weight));
    no.take(check_max_state_bytes(k_name, max_state_bytes));
    if n_features > 0 && max_bins >= 2 && min_state_bytes > cap {
        no.refuse(format!(
            "{k_name}: one active root leaf a tree with {n_features} features and {max_bins} \
             bins needs {min_state_bytes} bytes, past {cap_w}. {raise_w} or reduce max_bins.",
            cap_w = crate::cap_words::cap_paren(cap),
            raise_w = crate::cap_words::raise_at_least(min_state_bytes)
        ));
    }
}

#[cfg(test)]
mod cap_depth_tests;
#[cfg(test)]
mod certain_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod leaf_tests;
#[cfg(test)]
mod observer_tests;
#[cfg(test)]
mod stats_tests;
#[cfg(test)]
mod tree_tests;
