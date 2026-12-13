//! Split testing and candidate cut bounds for [`super::HoeffdingTreeClassifier`]
//! (review 2026-12-11, TREE-01, TREE-04, TREE-05).
//!
//! **Math library.** Every transcendental (`log2`, and the incomplete beta
//! inside `special::f_sf`) routes through `libm` so split decisions are
//! bit-identical across macOS, Linux, and Windows.

use serde::{Deserialize, Serialize};

use super::SplitCriterion;
use super::observer::GaussianObs;

/// Half-width, in pooled standard deviations, of the candidate threshold grid
/// under `merit_preprune = true` (review 2026-12-11, TREE-05; audited under
/// PLAN 702).
pub(crate) const CUT_SPAN_SD: f64 = 3.0;

/// Null-split test used under `merit_preprune = true` in
/// [`super::HoeffdingTreeClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitTest {
    /// One-way ANOVA F-test across class means from the per-class Gaussian
    /// observers (per-class Kish effective sizes, Bonferroni-adjusted over
    /// features `delta / k`), with Hoeffding's bound (`best > eps`) as
    /// fallback for spread-only splits.
    #[default]
    ClassMeans,
    /// Hoeffding's bound alone (`best > eps`).
    Hoeffding,
}

impl SplitTest {
    pub fn name(self) -> &'static str {
        match self {
            SplitTest::ClassMeans => "class_means",
            SplitTest::Hoeffding => "hoeffding",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "class_means" => Ok(SplitTest::ClassMeans),
            "hoeffding" => Ok(SplitTest::Hoeffding),
            other => Err(format!(
                "split_test must be \"class_means\" or \"hoeffding\", but it is {other:?}. Use \
                 one of those words."
            )),
        }
    }
}

/// Chan's merge of a feature's per-class Gaussian observers: pooled weight,
/// mean, and total sum of squared deviations.
pub(crate) fn pooled_obs(obs: &[GaussianObs]) -> (f64, f64, f64) {
    let (mut n, mut mean, mut s) = (0.0, 0.0, 0.0);
    for o in obs {
        if o.n <= 0.0 {
            continue;
        }
        if n == 0.0 {
            (n, mean, s) = (o.n, o.mean, o.s);
            continue;
        }
        let tot = n + o.n;
        let dlt = o.mean - mean;
        let ratio = o.n / tot;
        let between = dlt * dlt * (n * ratio);
        s = s + o.s + between;
        mean += dlt * ratio;
        n = tot;
    }
    (n, mean, s)
}

/// Candidate cut span `[cut_lo, cut_hi]` for one feature's per-class Gaussian
/// observers given their observed `[lo, hi]` (`lo < hi`, both finite).
///
/// Under `merit_preprune = true` (TREE-05), takes `mean ± 3 sd` of the pooled
/// leaf distribution (reliability-weights variance `S / (W - W2 / W)`),
/// clipped to `[lo, hi]`, falling back to `(lo, hi)` if the pooled variance is
/// non-positive or non-finite or the clipped span collapses. Under
/// `merit_preprune = false` (river mode), returns `(lo, hi)` untouched.
pub(crate) fn cut_bounds(
    obs: &[GaussianObs],
    w2: &[f64],
    lo: f64,
    hi: f64,
    merit_preprune: bool,
) -> (f64, f64) {
    if !merit_preprune {
        return (lo, hi);
    }
    let (w, mean, s) = pooled_obs(obs);
    let mut w2_tot = 0.0;
    for (o, &w2c) in obs.iter().zip(w2.iter()) {
        if o.n > 0.0 {
            w2_tot += w2c;
        }
    }
    if !(w > 0.0 && w2_tot > 0.0) {
        return (lo, hi);
    }
    let denom = w - w2_tot / w;
    if denom <= 0.0 {
        return (lo, hi);
    }
    let var = s / denom;
    if !(mean.is_finite() && var.is_finite() && var > 0.0) {
        return (lo, hi);
    }
    let half = CUT_SPAN_SD * var.sqrt();
    let a = (mean - half).max(lo);
    let b = (mean + half).min(hi);
    if a.is_finite() && b.is_finite() && b > a {
        (a, b)
    } else {
        (lo, hi)
    }
}

/// One-way ANOVA F-statistic across observed classes for one feature's
/// per-class Gaussian observers, using per-class Kish effective sizes
/// `n_c = W_c^2 / W2_c` (`r_c = W_c / W2_c`).
///
/// Returns `Some((f_stat, d1, d2))` with `d1 = m - 1` (`m >= 2` observed
/// classes) and `d2 = sum_c max(0, n_c - 1) > 0`. At unit weights
/// (`W2_c = W_c`), `r_c = 1`, `n_c = W_c`, `d2 = N - m`, and `f_stat` equals
/// `scipy.stats.f_oneway`'s statistic to floating-point rounding. Multiplying
/// every row's weight by any positive constant leaves `f_stat`, `d1`, and `d2`
/// unchanged, and class-skewed weights keep `E[SS_B] = (m - 1) sigma^2` and
/// `E[MS_W] = sigma^2` under the null.
///
/// When within-class spread is identically zero (`SS_W == 0`) with distinct
/// class means (`SS_B > 0`), returns `Some((f64::INFINITY, d1, d2))`; when
/// both are zero, returns `Some((0.0, d1, d2))`. Returns `None` when fewer
/// than 2 classes are observed, `d2 <= 0`, or sums overflow.
pub(crate) fn class_means_f_stat(obs: &[GaussianObs], w2: &[f64]) -> Option<(f64, f64, f64)> {
    let mut m = 0usize;
    let mut n_eff = 0.0;
    let mut grand_mean = 0.0;
    let mut ss_w = 0.0;
    let mut d2 = 0.0;
    for (o, &w2c) in obs.iter().zip(w2.iter()) {
        if !(o.n > 0.0 && w2c > 0.0) {
            continue;
        }
        let r_c = o.n / w2c;
        let n_c = o.n * r_c;
        if !(r_c.is_finite() && r_c > 0.0 && n_c.is_finite() && n_c > 0.0 && o.mean.is_finite()) {
            return None;
        }
        if m == 0 {
            grand_mean = o.mean;
            n_eff = n_c;
        } else {
            let next = n_eff + n_c;
            let ratio = n_c / next;
            let upd = grand_mean + ratio * (o.mean - grand_mean);
            grand_mean = if upd.is_finite() {
                upd
            } else {
                grand_mean * (1.0 - ratio) + o.mean * ratio
            };
            n_eff = next;
        }
        // Within-class effective degrees of freedom `(W_c - W2_c / W_c) * (W_c / W2_c) = n_c - 1`.
        // Guard against 1-ULP rounding above 0 on a single-observation class.
        let d_c = o.n - w2c / o.n;
        if d_c > 4.0 * f64::EPSILON * o.n {
            d2 += d_c * r_c;
        }
        ss_w += r_c * o.s;
        m += 1;
    }
    if m < 2 || !n_eff.is_finite() || !grand_mean.is_finite() {
        return None;
    }
    let d1 = (m - 1) as f64;
    if !(d2 > 0.0 && d2.is_finite()) || !(ss_w.is_finite() && ss_w >= 0.0) {
        return None;
    }
    let mut ss_b = 0.0;
    for (o, &w2c) in obs.iter().zip(w2.iter()) {
        if !(o.n > 0.0 && w2c > 0.0) {
            continue;
        }
        let n_c = o.n * (o.n / w2c);
        let diff = o.mean - grand_mean;
        ss_b += n_c * diff * diff;
    }
    if ss_b.is_nan() {
        return None;
    }
    if ss_w == 0.0 {
        let f_stat = if ss_b > 0.0 || ss_b.is_infinite() {
            f64::INFINITY
        } else {
            0.0
        };
        return Some((f_stat, d1, d2));
    }
    if ss_b.is_infinite() {
        return Some((f64::INFINITY, d1, d2));
    }
    let ms_b = ss_b / d1;
    let ms_w = ss_w / d2;
    let f_stat = ms_b / ms_w;
    if f_stat.is_nan() {
        None
    } else {
        Some((f_stat, d1, d2))
    }
}

/// Whether the one-way ANOVA class-means F-test rejects equality of class
/// means at Bonferroni-adjusted level `delta / n_features` (TREE-04).
pub(crate) fn anova_passes(obs: &[GaussianObs], w2: &[f64], delta: f64, n_features: usize) -> bool {
    let Some((f_stat, d1, d2)) = class_means_f_stat(obs, w2) else {
        return false;
    };
    if f_stat.is_infinite() {
        return f_stat.is_sign_positive();
    }
    if f_stat <= 0.0 {
        return false;
    }
    let p = crate::special::f_sf(f_stat, d1, d2);
    p.is_finite() && p * (n_features.max(1) as f64) < delta
}

/// Criterion merit range `R` for Hoeffding's bound.
///
/// Under `merit_preprune = true`:
/// - `InfoGain`: `log2(max(classes, 2))`
/// - `Gini`: `1 - 1 / max(classes, 2)` (TREE-04: maximum Gini impurity reduction)
/// - `Hellinger`: `sqrt(2)`
///
/// Under `merit_preprune = false` (river mode), Gini and Hellinger keep `1.0`.
#[inline]
pub(crate) fn split_range(criterion: SplitCriterion, classes: usize, river: bool) -> f64 {
    let c = classes.max(2) as f64;
    match criterion {
        SplitCriterion::Gini if river => 1.0,
        SplitCriterion::Gini => 1.0 - 1.0 / c,
        SplitCriterion::InfoGain => libm::log2(c),
        // `sqrt(a² + b²)` with `a, b` in `[-1, 1]`: a perfect split is
        // `sqrt 2` (review 584 M20-11).
        SplitCriterion::Hellinger if river => 1.0,
        SplitCriterion::Hellinger => std::f64::consts::SQRT_2,
    }
}

/// Whether the best candidate feature should split (TREE-01 & TREE-04).
///
/// Under `merit_preprune = true`:
/// `beats_null = best_m > eps || (best_m > 0.0 && anova_ok)` must hold on
/// EVERY split attempt, even when `eps < tau` breaks a tie between the top
/// two features:
/// `should = beats_null && second.is_none_or(|s| (best_m - s) > eps || eps < tau)`.
///
/// Under `merit_preprune = false` (river mode): untouched.
#[inline]
pub(crate) fn should_split(
    best_m: f64,
    second: Option<f64>,
    eps: f64,
    tau: f64,
    merit_preprune: bool,
    anova_ok: bool,
) -> bool {
    let ranks_above = second.is_none_or(|s| (best_m - s) > eps || eps < tau);
    if !merit_preprune {
        return ranks_above;
    }
    let beats_null = best_m > eps || (best_m > 0.0 && anova_ok);
    beats_null && ranks_above
}
