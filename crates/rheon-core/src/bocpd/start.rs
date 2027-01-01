//! The prior `bocpd`'s first rows set ([`DataPrior`]): each feature's mean and
//! variance without its far values (`warm_outlier_threshold`), and under the
//! full covariance how many rows that prior counts as and how far its
//! correlations are drawn to none ([`BocpdStart`]).
//!
//! # Far values
//!
//! The spread of the first rows decides what counts as a break for the
//! stream's life. One value far outside them makes it as wide as that value
//! is far, and every later break is then within it. So, a feature at a time,
//! over the held rows of weight above 0:
//!
//! 1. Two values are the same where they differ by at most `2^-26` of the
//!    larger ([`SAME`]), the square root of the variance's own floor. Where
//!    one value, in this sense, holds more than half the weight, that value
//!    is the regime and nothing is left out. Half is not more than half: a
//!    weight within the rounding of its sums of half is half ([`rounding`]).
//! 2. From the weighted median outward, the nearest values are kept until
//!    they hold more than half the weight.
//! 3. Then each next value `x` is held against the kept ones, of weighted
//!    mean `m`, reliability-weight variance `v` and Kish's size `n`:
//!
//!    ```text
//!    leave out x and all beyond it   if  (x - m)^2 > q(c, n - 1)^2 v (1 + 1/n)
//!    ```
//!
//!    the limit for one more value of the kept sample, `q` as
//!    [`crate::outlier`]'s and `c` the setting.
//!
//! The comparison decides which values the prior is made of, for the stream's
//! life, so its `expm1` is the `libm` crate's: the first of the cases that
//! need the copy, a comparison at the rounding that decides a discrete
//! outcome. [`crate::outlier`] calls the platform's, since a weight there is
//! continuous in the cut.
//!
//! # The full covariance
//!
//! A covariance of `d` features has `d (d + 1)/2` free values and a row brings
//! `d`, so the prior counts as `m = (d + 1)/2` rows, `ν₀ = d + 1 + m`, and its
//! mean `Ψ₀/(ν₀ − d − 1)` is the covariance it was given: `Ψ₀ = m·S`. Counted
//! as one row, as in 2.4.0, a new run's first predictions were those of a
//! `t` of 3 degrees of freedom at any `d`, and the run in progress kept ahead
//! of it. `S` has the variances above; its correlations come from the rows
//! with no value left out, drawn to 0 by Ledoit and Wolf's intensity for the
//! diagonal target ([`ledoit_wolf_diag`]), in a fixed scalar order so the
//! prior saved is the same bytes on every platform.

use serde::{Deserialize, Serialize};

use super::{Bocpd, BocpdCfg, BocpdEmission, DataPrior, WarmRow, definite, floored, settles};
use crate::shrink::ledoit_wolf_diag;

/// Two values are one where they differ by at most this share of the larger:
/// the square root of the variance's floor, `2^-52`.
const SAME: f64 = 1.0 / (1u64 << 26) as f64;

/// The most a sum of `w`'s values can be off half of it by rounding, each
/// weight a quotient. Where a weight is within it of half, it is taken as
/// half: otherwise weights such as 1 and 3, over the largest, would decide by
/// the order they are summed in.
fn rounding(w: &[f64], half: f64) -> f64 {
    2.0 * w.len() as f64 * f64::EPSILON * half
}

/// How the prior is made where the first rows, or `prior_scale` without a
/// `prior_nu`, set the full covariance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BocpdStart {
    /// The sample covariance, `Ψ₀` itself whatever `ν₀` is, `d + 2` by
    /// default: every release to 2.4.0, and what a configuration without the
    /// field means.
    #[default]
    Sample,
    /// `Ψ₀ = (ν₀ − d − 1)·S`, `ν₀` by default `d + 1 + (d + 1)/2`, and the
    /// correlations of `S` shrunk (the module docs).
    Shrunk,
}

impl BocpdStart {
    pub fn is_sample(&self) -> bool {
        *self == Self::Sample
    }
}

impl BocpdCfg {
    /// How the prior is made ([`BocpdStart`]).
    pub fn start(&self) -> BocpdStart {
        self.extras
            .as_deref()
            .map_or(BocpdStart::Sample, |e| e.start)
    }

    /// The scales from the rest at which a value of the first rows is left
    /// out of the prior; `None` where none is.
    pub fn warm_outlier_threshold(&self) -> Option<f64> {
        self.extras
            .as_deref()
            .and_then(|e| e.warm_outlier_threshold)
            .filter(|c| *c < f64::INFINITY)
    }

    /// The threshold's own refusals.
    pub(super) fn check_warm_outlier_threshold(&self, no: &mut crate::Refusals) {
        let Some(c) = self
            .extras
            .as_deref()
            .and_then(|e| e.warm_outlier_threshold)
        else {
            return;
        };
        // A NaN included.
        if c.partial_cmp(&1.0) != Some(std::cmp::Ordering::Greater) {
            no.refuse(format!(
                "bocpd: warm_outlier_threshold must be above 1, or inf to leave no value out, but \
                 it is {c}. Set warm_outlier_threshold to the number of standard deviations past \
                 which a value of the first rows does not count in the prior, such as the \
                 default 4."
            ));
        }
        for (given, name) in [
            (self.prior_scale.is_some(), "covariance_prior"),
            (self.emission == BocpdEmission::KnownVariance, "obs_var"),
        ] {
            if given {
                no.refuse(format!(
                    "bocpd: warm_outlier_threshold cannot be used with {name}: it says which of \
                     the first rows' values set the prior's spread, and {name} gives the spread. \
                     Leave out one of them."
                ));
            }
        }
    }

    /// The rows the full covariance's prior counts as beside what it needs to
    /// have a mean, `ν₀ − d − 1`: what multiplies a covariance into `Ψ₀`. 1
    /// where the prior's own scale is `Ψ₀`.
    pub(super) fn prior_rows(&self) -> f64 {
        let d = self.n_features as f64;
        if self.emission == BocpdEmission::Gaussian
            && self.n_features > 1
            && !self.start().is_sample()
        {
            self.nu0() - d - 1.0
        } else {
            1.0
        }
    }
}

/// Which held values set each feature's prior, `d` a row.
pub(super) struct Cells {
    kept: Vec<bool>,
    d: usize,
}

impl Cells {
    /// The values of `rows` the threshold `c` keeps; `None` where it keeps
    /// them all.
    pub(super) fn of(rows: &[WarmRow], d: usize, c: f64) -> Option<Self> {
        let top = rows.iter().map(|r| r.weight).fold(0.0, f64::max);
        let w: Vec<f64> = rows.iter().map(|r| r.weight / top).collect();
        let mut kept = vec![true; rows.len() * d];
        let mut any = false;
        let mut order: Vec<usize> = Vec::with_capacity(rows.len());
        for f in 0..d {
            let n = nearest_kept(|i| rows[i].x[f], &w, c, &mut order);
            for &i in &order[n..] {
                kept[i * d + f] = false;
                any = true;
            }
        }
        any.then_some(Self { kept, d })
    }

    #[cfg(test)]
    pub(super) fn kept(&self) -> &[bool] {
        &self.kept
    }

    /// Whether `row` has no value left out.
    pub(super) fn whole(&self, row: usize) -> bool {
        self.kept[row * self.d..(row + 1) * self.d]
            .iter()
            .all(|k| *k)
    }
}

/// The rows' order by distance from their weighted median, left in `order`,
/// and how many of the nearest the threshold keeps (the module docs).
fn nearest_kept(x: impl Fn(usize) -> f64, w: &[f64], c: f64, order: &mut Vec<usize>) -> usize {
    let n = w.len();
    let half = 0.5 * w.iter().sum::<f64>();
    let more = half + rounding(w, half);
    order.clear();
    order.extend(0..n);
    // Stable, so equal values, and equal distances, are in arrival order.
    order.sort_by(|&a, &b| x(a).total_cmp(&x(b)));
    // One value of more than half the weight.
    let mut held = 0.0;
    for (at, &i) in order.iter().enumerate() {
        let again = at > 0 && same(x(i), x(order[at - 1]));
        held = if again { held + w[i] } else { w[i] };
        if held > more {
            return n;
        }
    }
    let center = median(&x, w, half, order);
    order.sort_unstable();
    order.sort_by(|&a, &b| (x(a) - center).abs().total_cmp(&(x(b) - center).abs()));
    // The kept values' weight, its squares, mean and scatter.
    let (mut v1, mut v2, mut mean, mut m2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (at, &i) in order.iter().enumerate() {
        let (xi, wi) = (x(i), w[i]);
        let off = xi - mean;
        if v1 > more {
            let kish = v1 / v2 * v1;
            let reliable = v1 - v2 / v1;
            if m2 > 0.0
                && reliable > 0.0
                && off * off > cut_squared(c, kish - 1.0) * (m2 / reliable) * (1.0 + 1.0 / kish)
                && !same(xi, mean)
            {
                return at;
            }
        }
        v1 += wi;
        v2 += wi * wi;
        let step = off * (wi / v1);
        mean += step;
        m2 += wi * off * (xi - mean);
    }
    n
}

/// The least value with more than `half` the weight at or under it; where a
/// value has exactly `half`, the midpoint with the next.
pub(super) fn median(x: impl Fn(usize) -> f64, w: &[f64], half: f64, sorted: &[usize]) -> f64 {
    let mut under = 0.0;
    let tie = rounding(w, half);
    for (at, &i) in sorted.iter().enumerate() {
        under += w[i];
        if under > half + tie {
            return x(i);
        }
        if under >= half - tie
            && let Some(&next) = sorted.get(at + 1)
        {
            return 0.5 * x(i) + 0.5 * x(next);
        }
    }
    x(sorted[sorted.len() - 1])
}

fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= SAME * a.abs().max(b.abs())
}

/// [`crate::outlier::Threshold::cut_squared`] by the `libm` crate (the module
/// docs).
fn cut_squared(c: f64, nu: f64) -> f64 {
    let r = (8.0 * nu + 3.0) / (8.0 * nu + 1.0);
    nu * libm::expm1(c * c * r * r / nu)
}

impl Cells {
    /// Feature `f`'s weighted mean and variance over its kept values, as
    /// [`DataPrior::of`] takes them over every row.
    fn moments(&self, rows: &[WarmRow], f: usize) -> (f64, f64) {
        let kept = || {
            let on = self.kept.iter().skip(f).step_by(self.d);
            rows.iter().zip(on).filter(|(_, k)| **k).map(|(r, _)| r)
        };
        let top = kept().map(|r| r.weight).fold(0.0, f64::max);
        let (mut v1, mut v2, mut mean) = (0.0, 0.0, 0.0);
        for r in kept() {
            let w = r.weight / top;
            v1 += w;
            v2 += w * w;
            mean += w * r.x[f];
        }
        mean /= v1;
        let reliable = v1 - v2 / v1;
        let denom = if reliable > 0.0 { reliable } else { v1 };
        let ss: f64 = kept()
            .map(|r| {
                let off = r.x[f] - mean;
                r.weight / top * off * off
            })
            .sum();
        (mean, floored(ss / denom, mean))
    }

    /// Whether every feature's kept values set its variance as closely as the
    /// warm-up waits for.
    fn settled(&self, rows: &[WarmRow]) -> bool {
        (0..self.d).all(|f| {
            let on = self.kept.iter().skip(f).step_by(self.d);
            let (v1, v2) = rows
                .iter()
                .zip(on)
                .filter(|(_, k)| **k)
                .fold((0.0, 0.0), |(a, b), (r, _)| {
                    (a + r.weight, b + r.weight * r.weight)
                });
            settles(v1, v2, rows.len(), self.d, false)
        })
    }
}

/// The correlations of `rows` about their own weighted mean, row-major, and
/// Ledoit and Wolf's intensity for them, `n` their Kish's size; `None` for
/// fewer than two rows, or a feature that does not vary over them.
fn correlations(rows: &[&WarmRow], d: usize) -> Option<(Vec<f64>, f64)> {
    if rows.len() < 2 {
        return None;
    }
    let top = rows.iter().map(|r| r.weight).fold(0.0, f64::max);
    let (mut v1, mut v2) = (0.0, 0.0);
    let mut mean = vec![0.0; d];
    for r in rows {
        let w = r.weight / top;
        v1 += w;
        v2 += w * w;
        for (m, x) in mean.iter_mut().zip(&r.x) {
            *m += w * x;
        }
    }
    mean.iter_mut().for_each(|m| *m /= v1);
    let mut c = vec![0.0; d * d];
    for r in rows {
        let w = r.weight / top;
        for i in 0..d {
            for j in i..d {
                c[i * d + j] += w * (r.x[i] - mean[i]) * (r.x[j] - mean[j]);
            }
        }
    }
    let sd: Vec<f64> = (0..d).map(|i| c[i * d + i].sqrt()).collect();
    // A NaN included.
    if !sd.iter().all(|s| *s > 0.0) {
        return None;
    }
    let mut off2 = 0.0;
    for i in 0..d {
        c[i * d + i] = 1.0;
        for j in i + 1..d {
            let r = c[i * d + j] / (sd[i] * sd[j]);
            c[i * d + j] = r;
            c[j * d + i] = r;
            off2 += 2.0 * r * r;
        }
    }
    // `Σ_{i≠j} E_w[z_i² z_j²]`, `z_i² = (x_i − m_i)² / (c_ii / V₁)`.
    let mut fourth = 0.0;
    let mut z2 = vec![0.0; d];
    for r in rows {
        for (i, z) in z2.iter_mut().enumerate() {
            let z1 = (r.x[i] - mean[i]) / sd[i];
            *z = z1 * z1 * v1;
        }
        let mut pairs = 0.0;
        for i in 0..d {
            for j in i + 1..d {
                pairs += z2[i] * z2[j];
            }
        }
        fourth += 2.0 * (r.weight / top) * pairs;
    }
    let s = ledoit_wolf_diag(d, off2, fourth / v1, Some(v1 / v2 * v1));
    Some((c, s))
}

impl DataPrior {
    /// The prior `rows` set under `cfg`: [`DataPrior::of`]'s, to the bit,
    /// where no value is left out and its form is that
    /// ([`BocpdStart::Sample`]); else the module docs'.
    pub(super) fn set(rows: &[WarmRow], cfg: &BocpdCfg) -> Self {
        let d = cfg.n_features;
        let full = cfg.emission == BocpdEmission::Gaussian;
        let mut p = Self::of(rows, d, full);
        let shrunk = full && d > 1 && !cfg.start().is_sample();
        p.nu0 = shrunk.then(|| cfg.nu0());
        let cells = cfg
            .warm_outlier_threshold()
            .and_then(|c| Cells::of(rows, d, c));
        if cfg.prior_scale.is_some() || (cells.is_none() && !shrunk) {
            return p;
        }
        if let Some(cells) = &cells {
            for f in 0..d {
                (p.mean[f], p.scale[f * d + f]) = cells.moments(rows, f);
            }
        }
        if !full {
            return p;
        }
        for i in 0..d {
            for j in 0..d {
                if i != j {
                    p.scale[i * d + j] = 0.0;
                }
            }
        }
        // `d` rows or fewer say nothing of a correlation that holds, as in
        // [`DataPrior::of`]; the rest is read from the rows left whole.
        let whole: Vec<&WarmRow> = rows
            .iter()
            .enumerate()
            .filter(|(i, _)| cells.as_ref().is_none_or(|c| c.whole(*i)))
            .map(|(_, r)| r)
            .collect();
        if rows.len() > d
            && let Some((r, s)) = correlations(&whole, d)
        {
            let keep = if shrunk { 1.0 - s } else { 1.0 };
            let sd: Vec<f64> = (0..d).map(|i| p.scale[i * d + i].sqrt()).collect();
            let mut drawn = p.scale.clone();
            for i in 0..d {
                for j in 0..d {
                    if i != j {
                        drawn[i * d + j] = keep * r[i * d + j] * (sd[i] * sd[j]);
                    }
                }
            }
            if definite(&drawn, d) {
                p.scale = drawn;
            }
        }
        let m = cfg.prior_rows();
        p.scale.iter_mut().for_each(|v| *v *= m);
        p
    }
}

impl Bocpd {
    /// `ν₀` as the model reads it: the one the prior was made for, or the
    /// cfg's.
    #[inline]
    pub(super) fn nu0(&self) -> f64 {
        match &self.data_prior {
            Some(DataPrior { nu0: Some(v), .. }) => *v,
            _ => self.cfg.nu0(),
        }
    }

    /// Whether a warm-up held to its condition
    /// ([`BocpdCfg::warms_by_condition`]) has the rows it waits for: those
    /// that set each scale to [`super::SCALE_REL_SE`]; and with a threshold,
    /// those each feature's kept values need for the same, or twice the rows
    /// the whole ones first did at. More than half the weight is always kept,
    /// so at equal weights the kept ones meet it by then.
    pub(super) fn warm_ready(&self) -> bool {
        let d = self.cfg.n_features;
        let full = self.full();
        let (mut v1, mut v2) = (0.0, 0.0);
        let mut first = None;
        let mut now = false;
        for (at, r) in self.warm.iter().enumerate() {
            v1 += r.weight;
            v2 += r.weight * r.weight;
            now = settles(v1, v2, at + 1, d, full);
            if now && first.is_none() {
                first = Some(at + 1);
            }
        }
        let Some(c) = self.cfg.warm_outlier_threshold() else {
            return now;
        };
        first.is_some_and(|first| {
            self.warm.len() >= 2 * first
                || (now
                    && Cells::of(&self.warm, d, c).is_none_or(|cells| cells.settled(&self.warm)))
        })
    }
}
