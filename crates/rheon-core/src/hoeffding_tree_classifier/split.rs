//! Split testing and candidate cut bounds for [`super::HoeffdingTreeClassifier`]
//! (review 2026-12-11, TREE-01, TREE-04, TREE-05).
//!
//! **Math library.** Every transcendental (`log2`, and the incomplete beta
//! inside `special::f_sf`) routes through `libm` so split decisions are
//! bit-identical across macOS, Linux, and Windows.

use serde::{Deserialize, Serialize};

use super::SplitCriterion;
use super::observer::{GaussianObs, NzObs};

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

/// Pooled `(mean, sd)` of one feature's per-class Gaussian observers from
/// reliability-weights variance `S / (W - W2 / W)` (`None` when pooled
/// variance is not positive and finite).
#[inline]
pub(crate) fn pooled_mean_sd(obs: &[GaussianObs], w2_tot: f64) -> Option<(f64, f64)> {
    mean_sd_of(pooled_obs(obs), w2_tot)
}

/// `(mean, sd)` of a pooled `(weight, mean, sum of squared deviations)` whose
/// rows' squared weights sum to `w2_tot`, as [`pooled_mean_sd`] reads them.
#[inline]
fn mean_sd_of((w, mean, s): (f64, f64, f64), w2_tot: f64) -> Option<(f64, f64)> {
    if !(w > 0.0 && w2_tot > 0.0) {
        return None;
    }
    let denom = w - w2_tot / w;
    if !denom.is_finite() || denom <= 4.0 * f64::EPSILON * w {
        return None;
    }
    let var = s / denom;
    if !(mean.is_finite() && var.is_finite() && var > 0.0) {
        return None;
    }
    let sd = var.sqrt();
    (sd.is_finite() && sd > 0.0).then_some((mean, sd))
}

/// Asymptotic half-width (in pooled sample standard deviations) for causal
/// clipping of incoming values folded into per-class Gaussian observers under
/// `merit_preprune`. At `4.0` standard deviations (`2 * Phi(-4) ≈ 6.3e-5`),
/// clean Gaussian leaves see virtually no clipping while single gross outliers
/// and heavy tails cannot inflate a class variance enough to trip false splits.
pub(crate) const CLIP_SPAN_SD: f64 = 4.0;

/// Finite-sample Student-t prediction half-width multiplier (in pooled sample
/// standard deviations) matching the two-sided normal `CLIP_SPAN_SD` tail
/// probability `2 * Phi(-4) ≈ 6.3e-5` at Kish effective sample size `n_eff`:
/// `t_{nu}(Phi(4)) * sqrt(1 + 1 / n_eff)` with `nu = n_eff - 1`.
///
/// Returns `None` while `nu <= 2` (`n_eff <= 3`), where the Student-t
/// predictive distribution has infinite variance, so early observations are
/// not falsely clipped before a usable spread estimate exists. As `n_eff`
/// grows, converges smoothly to [`CLIP_SPAN_SD`] (`4.0`).
#[inline]
pub(crate) fn clip_span_sd(n_eff: f64) -> Option<f64> {
    if !(n_eff.is_finite() && n_eff > 3.0) {
        return None;
    }
    let nu = n_eff - 1.0;
    let inv = 1.0 / nu;
    // 4-term Cornish-Fisher expansion of t_{nu}(Phi(4.0)) at z = 4.0:
    //   g1 = (z^3 + z) / 4 = 17.0
    //   g2 = (5 z^5 + 16 z^3 + 3 z) / 96 = 64.125
    //   g3 = (3 z^7 + 19 z^5 + 17 z^3 - 15 z) / 384 = 181.34375
    //   g4 = (79 z^9 + 776 z^7 + 1482 z^5 - 1920 z^3 - 945 z) / 92160 = 377.758984375
    const G1: f64 = 17.0;
    const G2: f64 = 64.125;
    const G3: f64 = 181.343_75;
    const G4: f64 = 377.758_984_375;
    let t_q = CLIP_SPAN_SD + inv * (G1 + inv * (G2 + inv * (G3 + inv * G4)));
    let span = (t_q * (1.0 + 1.0 / n_eff).sqrt()).min(2.0 * CLIP_SPAN_SD);
    (span.is_finite() && span > 0.0).then_some(span)
}

/// Causal pooled-span clip for class observer updates under `merit_preprune`:
/// clamps `x` to `[mean - span_sd * sd, mean + span_sd * sd]` of the feature's
/// pooled observer distribution as it stood before this row, leaving `x`
/// untouched while fewer than two classes have been seen or pooled variance is
/// not yet usable.
#[inline]
pub(crate) fn clip_to_pooled_span(obs: &[GaussianObs], w2_tot: f64, span_sd: f64, x: f64) -> f64 {
    if obs.iter().filter(|o| o.n > 0.0).count() < 2 {
        return x;
    }
    let Some((mean, sd)) = pooled_mean_sd(obs, w2_tot) else {
        return x;
    };
    clamp_to(mean, span_sd * sd, x)
}

/// Whether a squared half-span `span^2 var` is compared with a squared distance
/// as finely as the clip's own edge is set: finite, and large enough that the
/// variance in it is no subnormal number, whose few bits place the edge apart
/// from it (values near 1e-162). `span` is at most `2 CLIP_SPAN_SD`, so `var` is
/// normal from `span^2 = 64` times the least normal number up.
///
/// One comparison of the bits, which order as the numbers do from 0 up and
/// put a negative number and a NaN past infinity.
#[inline]
pub(crate) fn is_exact(half_sq: f64) -> bool {
    const LEAST: u64 = (128.0 * f64::MIN_POSITIVE).to_bits();
    const ENDLESS: u64 = f64::INFINITY.to_bits();
    half_sq.to_bits().wrapping_sub(LEAST) < ENDLESS - LEAST
}

/// `x` held to `mean ± half`, or as it is where that is no finite span.
#[inline]
fn clamp_to(mean: f64, half: f64, x: f64) -> f64 {
    let (lo, hi) = (mean - half, mean + half);
    if lo.is_finite() && hi.is_finite() && lo < hi {
        x.clamp(lo, hi)
    } else {
        x
    }
}

/// The nonzero value `x` as a feature's nonzero statistics `nz` take it: held
/// to the pooled span of the nonzero values before it, by the rule
/// [`clip_to_pooled_span`] holds an observer's value to, read from the nonzero
/// rows alone. So an outlier enters as the span's edge whether it comes before
/// the feature's first zero, where the observers clip it, or after; and a rare
/// value is not taken for one because the zeros around it are many. The
/// nonzero rows' squared weight is read at each class's mean row weight
/// `w2[c] / n` (`obs` the feature's observers, `w2` the classes' `W2`), which
/// is exact at unit weights and before the first zero.
pub(crate) fn clip_to_nonzero_span(nz: &[NzObs], obs: &[GaussianObs], w2: &[f64], x: f64) -> f64 {
    let of = super::pooled(nz);
    let (w, mean, s) = of;
    // The span is never under CLIP_SPAN_SD, nor the variance under `s / w`, so
    // a value well inside those needs neither: no division and no root. (With
    // one class `x` is what it returns too.)
    let near = CLIP_SPAN_SD * CLIP_SPAN_SD * (1.0 - 1e-12) * s;
    let dx = x - mean;
    if dx * dx * w < near && is_exact(near) && s > 8.0 * f64::MIN_POSITIVE * w && mean.abs() < 1e300
    {
        return x;
    }
    super::switches::nz_clamp();
    let (mut classes, mut w2_nz) = (0u32, 0.0);
    for ((z, o), &w2c) in nz.iter().zip(obs).zip(w2) {
        if z.n > 0.0 {
            classes += 1;
            w2_nz += if z.n == o.n { w2c } else { z.n * (w2c / o.n) };
        }
    }
    if classes < 2 {
        return x;
    }
    let span = clip_span_sd(crate::hoeffding_tree_regressor::qo::kish_n(w, w2_nz));
    match (span, mean_sd_of(of, w2_nz)) {
        (Some(span_sd), Some((mean, sd))) => clamp_to(mean, span_sd * sd, x),
        _ => x,
    }
}

/// Cold exact clamp path for [`PooledClipPlan::clip`] when an observation is
/// outside (or within `1e-12` of) the `±span_sd` pooled envelope, or when
/// variance/mean is non-normal.
#[cold]
#[inline(never)]
fn clip_from_pooled(mean: f64, s: f64, denom: f64, span_sd: f64, x: f64) -> f64 {
    super::switches::cold_clip();
    let var = s / denom;
    if !(mean.is_finite() && var.is_finite() && var > 0.0) {
        return x;
    }
    let sd = var.sqrt();
    if !(sd.is_finite() && sd > 0.0) {
        return x;
    }
    clamp_to(mean, span_sd * sd, x)
}

/// Compact per-row precomputed Chan-merge schedule for [`clip_to_pooled_span`]
/// across all `k` features of a leaf whose per-class observer weights
/// `obs[f*nc + c].n` are identical across features.
///
/// Specializes the common 2-class and 3-class active cases in registers
/// (no stack array initialization or inner loop) and skips division and
/// `var.sqrt()` on every in-bounds observation, remaining bit-identical to
/// [`clip_to_pooled_span`]: a value within `1e-12` of the span's edge, and any
/// where [`is_exact`] fails, takes that path.
pub(crate) enum PooledClipPlan {
    Clip2 {
        c0: u8,
        c1: u8,
        r1: f64,
        nr1: f64,
        denom: f64,
        span_sd: f64,
        scale_safe: f64,
    },
    Clip3 {
        c0: u8,
        c1: u8,
        c2: u8,
        r1: f64,
        nr1: f64,
        r2: f64,
        nr2: f64,
        denom: f64,
        span_sd: f64,
        scale_safe: f64,
    },
    Generic {
        w2_tot: f64,
        span_sd: f64,
    },
}

impl PooledClipPlan {
    /// Build a row's clip plan from feature 0's class observers (`obs_f0`),
    /// returning `None` when fewer than two classes have been observed or
    /// pooled variance cannot be usable on this row.
    #[inline]
    pub(crate) fn prepare(obs_f0: &[GaussianObs], w2_tot: f64, span_sd: f64) -> Option<Self> {
        if !(w2_tot > 0.0 && span_sd.is_finite() && span_sd > 0.0) {
            return None;
        }
        let mut active = [0u8; 4];
        let mut na = 0usize;
        for (c, o) in obs_f0.iter().enumerate() {
            if o.n > 0.0 {
                if na < 4 {
                    active[na] = c as u8;
                }
                na += 1;
            }
        }
        if na < 2 {
            return None;
        }
        if na == 2 && obs_f0.len() <= u8::MAX as usize {
            let (c0, c1) = (active[0], active[1]);
            let n0 = obs_f0[c0 as usize].n;
            let n1 = obs_f0[c1 as usize].n;
            let n = n0 + n1;
            if !n.is_finite() || n <= 0.0 {
                return None;
            }
            let denom = n - w2_tot / n;
            if !denom.is_finite() || denom <= 4.0 * f64::EPSILON * n {
                return None;
            }
            let r1 = n1 / n;
            let nr1 = n0 * r1;
            let scale_safe = ((span_sd * span_sd) * (1.0 - 1e-12)) / denom;
            return Some(Self::Clip2 {
                c0,
                c1,
                r1,
                nr1,
                denom,
                span_sd,
                scale_safe,
            });
        }
        if na == 3 && obs_f0.len() <= u8::MAX as usize {
            let (c0, c1, c2) = (active[0], active[1], active[2]);
            let n0 = obs_f0[c0 as usize].n;
            let n1 = obs_f0[c1 as usize].n;
            let n2 = obs_f0[c2 as usize].n;
            let tot1 = n0 + n1;
            let r1 = n1 / tot1;
            let nr1 = n0 * r1;
            let n = tot1 + n2;
            if !n.is_finite() || n <= 0.0 {
                return None;
            }
            let denom = n - w2_tot / n;
            if !denom.is_finite() || denom <= 4.0 * f64::EPSILON * n {
                return None;
            }
            let r2 = n2 / n;
            let nr2 = tot1 * r2;
            let scale_safe = ((span_sd * span_sd) * (1.0 - 1e-12)) / denom;
            return Some(Self::Clip3 {
                c0,
                c1,
                c2,
                r1,
                nr1,
                r2,
                nr2,
                denom,
                span_sd,
                scale_safe,
            });
        }
        Some(Self::Generic { w2_tot, span_sd })
    }

    /// Clip `x` against one feature's per-class observers (`obs`, length `nc`),
    /// bit-identical to [`clip_to_pooled_span`].
    #[inline]
    pub(crate) fn clip(&self, obs: &[GaussianObs], x: f64) -> f64 {
        match *self {
            Self::Clip2 {
                c0,
                c1,
                r1,
                nr1,
                denom,
                span_sd,
                scale_safe,
            } => {
                let o0 = &obs[c0 as usize];
                let o1 = &obs[c1 as usize];
                let d1 = o1.mean - o0.mean;
                let s = o0.s + o1.s + d1 * d1 * nr1;
                let mean = o0.mean + d1 * r1;
                let dx = x - mean;
                let bound = scale_safe * s;
                if dx * dx < bound && is_exact(bound) && mean.abs() < 1e300 {
                    x
                } else {
                    clip_from_pooled(mean, s, denom, span_sd, x)
                }
            }
            Self::Clip3 {
                c0,
                c1,
                c2,
                r1,
                nr1,
                r2,
                nr2,
                denom,
                span_sd,
                scale_safe,
            } => {
                let o0 = &obs[c0 as usize];
                let o1 = &obs[c1 as usize];
                let o2 = &obs[c2 as usize];
                let d1 = o1.mean - o0.mean;
                let s1 = o0.s + o1.s + d1 * d1 * nr1;
                let m1 = o0.mean + d1 * r1;
                let d2 = o2.mean - m1;
                let s = s1 + o2.s + d2 * d2 * nr2;
                let mean = m1 + d2 * r2;
                let dx = x - mean;
                let bound = scale_safe * s;
                if dx * dx < bound && is_exact(bound) && mean.abs() < 1e300 {
                    x
                } else {
                    clip_from_pooled(mean, s, denom, span_sd, x)
                }
            }
            Self::Generic { w2_tot, span_sd } => clip_to_pooled_span(obs, w2_tot, span_sd, x),
        }
    }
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
    let mut w2_tot = 0.0;
    for (o, &w2c) in obs.iter().zip(w2.iter()) {
        if o.n > 0.0 {
            w2_tot += w2c;
        }
    }
    let Some((mean, sd)) = pooled_mean_sd(obs, w2_tot) else {
        return (lo, hi);
    };
    let half = CUT_SPAN_SD * sd;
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
/// Under `merit_preprune = true` (current rules):
/// - `InfoGain`: `log2(max(classes, 2))`
/// - `Gini`: `1 - 1 / max(classes, 2)` (TREE-04: maximum Gini impurity reduction)
/// - `Hellinger`: `sqrt(2)`
///
/// Under `legacy_v210 = true` (restored schema <= 73 `merit_preprune = true`
/// trees), Gini keeps `2.1.0`'s range `1.0` while Hellinger keeps `sqrt(2)`.
/// Under `merit_preprune = false` (river mode), Gini and Hellinger keep `1.0`.
#[inline]
pub(crate) fn split_range(
    criterion: SplitCriterion,
    classes: usize,
    river: bool,
    legacy_v210: bool,
) -> f64 {
    let c = classes.max(2) as f64;
    match criterion {
        SplitCriterion::Gini if river || legacy_v210 => 1.0,
        SplitCriterion::Gini => 1.0 - 1.0 / c,
        SplitCriterion::InfoGain => libm::log2(c),
        // `sqrt(a² + b²)` with `a, b` in `[-1, 1]`: a perfect split is
        // `sqrt 2` (review 584 M20-11).
        SplitCriterion::Hellinger if river => 1.0,
        SplitCriterion::Hellinger => std::f64::consts::SQRT_2,
    }
}

/// Whether the best candidate feature should split (TREE-01, TREE-04, SPL-03, STC-01).
///
/// Under `merit_preprune = true` and `legacy_v210 = false`:
/// `beats_null = best_m > eps || (best_m > 0.0 && best_anova_ok)` must hold on
/// EVERY split attempt, even when `eps < tau` breaks a tie between the top
/// two features; and the winner ranks only against a runner-up that itself
/// beats the null (`second_beats_null = second > eps || (second > 0.0 && second_anova_ok)`):
/// `should = beats_null && second.is_none_or(|s| (best_m - s) > eps || eps < tau || !second_beats_null)`.
///
/// Under `merit_preprune = true` and `legacy_v210 = true` (restored schema <= 73
/// states): restores `2.1.0`'s tie-arm rule (`(best_m - s) > eps || eps < tau`
/// whenever `second > 0.0`, else `best_m > eps`).
///
/// Under `merit_preprune = false` (river mode): untouched.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn should_split(
    best_m: f64,
    second: Option<f64>,
    eps: f64,
    tau: f64,
    merit_preprune: bool,
    legacy_v210: bool,
    best_anova_ok: bool,
    second_anova_ok: bool,
) -> bool {
    if !merit_preprune {
        return second.is_none_or(|s| (best_m - s) > eps || eps < tau);
    }
    if legacy_v210 {
        return match second {
            Some(s) if s > 0.0 => (best_m - s) > eps || eps < tau,
            _ => best_m > eps,
        };
    }
    let beats_null = best_m > eps || (best_m > 0.0 && best_anova_ok);
    if !beats_null {
        return false;
    }
    second.is_none_or(|s| {
        let second_beats_null = s > eps || (s > 0.0 && second_anova_ok);
        (best_m - s) > eps || eps < tau || !second_beats_null
    })
}
