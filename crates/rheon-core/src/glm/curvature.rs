//! `glm`'s past rows' curvature re-read at the fit (docs/PLAN.md task
//! 871).
//!
//! A past row's Fisher weight is the family's at the fit that scored it,
//! but the decayed likelihood's maximum, `GLM(freq_weights = λ^age)`,
//! weighs every row at the fit it ends at. Under the log link of a family
//! whose variance is `μᵖ`, `W = μ^(2−p)`, so a fit that moves every row's
//! `η` by `δ` multiplies every row's weight by `e^((2−p)δ)`. With the
//! intercept unpenalized, `e₀'G'(G' + P)⁻¹ = e₀'` exactly, so the Newton
//! step a row takes moves `η` on the rows' Fisher-weighted mean of `x̃` by
//! `a = s / G'₀₀`, the row's score on the intercept over the corner of
//! `G' = λG + c x̃x̃'`, known before any solve; the exact move of the level
//! it stands for is `ln(1 + a)`. Each learned row, once the start is over
//! (its level found and its refit run or given up, which puts the batch
//! fit's own curvature in `G` where it ran), takes
//!
//! ```text
//! σ = (1 + a)^(2−p),   1 + a = (λG₀₀ + w y μ^(1−p)) / (λG₀₀ + w μ^(2−p))
//! step = (G' + P/σ)⁻¹ s x̃          (the Newton step from the fit before)
//! G ← σ G'
//! ```
//!
//! `1 + a` is above 0 wherever the history or the target is. The factor
//! the solve leaves, of `G' + P/σ`, is `1/√σ` times that of the state's
//! `G + P`, so the next row's gate reads it as before, and no second factor
//! is formed. For the Poisson `1 + a` needs no `pow`, and `G₀₀ ← λG₀₀ + w
//! y`: from the commit on, the corner is the decayed sum of the targets,
//! the maximum's own by the intercept's score equation, plus what it held
//! at the commit less that sum, decayed (`drift_tests`). That is the
//! Poisson gate's bound on the intercept's information, the decayed sum of
//! the events less half a row ([`super::Glm::reading_of`]): the bound now
//! holds the reading at its own small-count margin, `1 + ρ/(2Σλ^a w y)`
//! times the reading, where before it held only where the fit's mean was
//! above the events'. On a solve cadence a row's `σ` needs no solve: `G`
//! and the block's steps are scaled a row at a time, so the block's solve
//! is its Newton step at `G` over the product of the `σ`s and the penalty
//! over it, as on the per-row path.
//!
//! With the curvature frozen, the level the recursion holds under a
//! drifting log-level is the Fisher-weighted mean of the past log-levels,
//! where the maximum's is the log of the mean of their means: by Jensen's
//! inequality the recursion sat above the maximum by about half the
//! level's decayed variance over the memory, `(r τ)²/2` for a drift of `r`
//! a row and `τ = half_life / ln 2`, which does not shrink with the rows.
//! Under a Poisson log-level rising or falling by 1.5 over 6,000 rows (two
//! features, the same 8 seeds each way), frozen, the fit sat on average 0.9
//! to 1.0, 4.3 to 5.1 and 5.7 to 8.5 of the maximum's standard errors from
//! it in its farthest coefficient at half-lives of 500, 1,500 and 5,000
//! rows; re-read, 0.05, 0.15 to 0.18 and 0.32 to 0.46 (at most 0.97, the
//! slopes' moves, which it takes to first order); a level stream 0.01 to
//! 0.02 either way. A Tweedie at `p = 1.5`: 0.25 to 0.35, 1.5 and 2.0 to
//! 2.5 frozen, 0.03, 0.06 to 0.08 and 0.14 to 0.16 (at most 0.32) re-read.
//! Both fits
//! trail the drifting truth by about `r τ` (a decayed fit has no trend
//! term), so the difference is between two estimates of the same trailing
//! target, and either one's error to the truth is that lag.
//!
//! What it does not do. It is exact where the fit moved only its level and
//! first order where a slope moved: under a slope rising by 1 over 6,000
//! rows at a half-life of 1,500 the fit stays 1.95 of the maximum's
//! standard errors from it (3.51 frozen), falling 2.32 (2.33), level and
//! slope together 5.33 (6.98). And at low information it is no nearer:
//! at a half-life of 30 rows and means of 0.2 to 0.6 the drift term it
//! removes, `(r τ)²/2`, is about `6·10⁻⁵`, and what it adds is the level's
//! noise in `G`'s scale; there the fit's error to the truth is 1% to 4%
//! larger re-read, and at 100 rows a wash.
//!
//! The Poisson and the Tweedie take it (`2 − p` of 1 and `2 − p`), the
//! inverse Gaussian too (`−1`); the Gamma's weight is 1 at every fit, and
//! the binomial's and the negative binomial's weights are no power of the
//! mean, so their curvature stays where each row put it, and the
//! second-order gap stays with them. Its cost is a divide, a `pow` beside
//! the Poisson, `k(k+1)/2` multiplies on `G` and `k + 1` on the penalty, and
//! `k(k+1)/2` on the cached factor where the next row's gate reads it: no
//! second factorization and no state. On 95,000 rows of a log-link fit
//! with its refit run (half-life 5,000, one thread, best of 7, four runs
//! interleaved with the build before it on an arm64 Mac), the Poisson took
//! 645 to 667 ns a row against 616 to 642 at `k = 5` (about 5%) and 4,339
//! to 4,463 against 4,238 to 4,345 at `k = 20` (1% to 3%); the Tweedie at
//! `p = 1.5`, 679 to 702 against 649 to 669 (about 5%) and 4,383 to 4,511
//! against 4,289 to 4,340 (2% to 4%); the binomial, which does not take
//! it, the same. The load was 6 to 18 for the first three runs and up to
//! 50 for the fourth.

use super::*;

impl Glm {
    /// The power `2 − p` by which target `j`'s past rows' curvature follows
    /// the fit ([`curvature_power`]), where the re-read applies to a row
    /// that teaches it (the module docs): under the log link of a family
    /// whose variance is a power of its mean, beside the intercept (without
    /// it `G` holds no Fisher-weighted mean of the rows), once the start is
    /// over -- its level found, and its refit run or given up. Before, its
    /// steps are the start's, held by its cap, and the refit replaces `G`
    /// with the batch fit's own curvature.
    pub(super) fn rereads(&self, j: usize) -> Option<f64> {
        #[cfg(test)]
        if self.work.frozen_curvature {
            return None;
        }
        let e = curvature_power(&self.cfg.family())?;
        (self.cfg.fit_intercept && !self.waits(j) && self.refit.get(j).is_none_or(|r| r.done))
            .then_some(e)
    }
}

/// The scale `σ = (1 + a)^e` of the past rows' curvature at the fit a row's
/// step moves to (the module docs): `a = s / G'₀₀`, `s` the row's score on
/// the intercept and `G'` the rows' curvature with the row in it (packed,
/// its corner first). `None` where it leaves `G` as it is: a corner that is
/// not above 0, a `1 + a` that is not, a scale of 1, or one that would
/// leave `G` not finite (read off its diagonal: `G` is a sum of `c x̃x̃'`,
/// so no entry is larger than the largest diagonal one).
pub(super) fn scale(e: f64, s: f64, g: &[f64]) -> Option<f64> {
    let g00 = *g.first()?;
    if g00.is_nan() || g00 <= 0.0 {
        return None;
    }
    let one = 1.0 + s / g00;
    if !(one > 0.0 && one.is_finite()) {
        return None;
    }
    let sigma = if e == 1.0 { one } else { one.powf(e) };
    let mut top = 0.0f64;
    let mut i = 0;
    let mut d = 0;
    while d < g.len() {
        top = top.max(g[d]);
        i += 1;
        d += i + 1;
    }
    (sigma != 1.0 && sigma > 0.0 && sigma.is_finite() && (top * sigma).is_finite()).then_some(sigma)
}

/// The power `2 − p` by which each past row's Fisher weight follows its
/// mean under the log link, `W = μ^(2−p)` for a variance `μᵖ` (the Poisson
/// 1, the Tweedie its own, the inverse Gaussian −1): where the fit moves
/// every row's `η` by `δ`, every `W` is `e^((2−p)δ)` times what it was.
/// `None` where `W` is no power of the mean (the binomial, the negative
/// binomial, every other link) or does not move with it (the Gamma, `p =
/// 2`): the module docs.
pub(super) fn curvature_power(fam: &Family) -> Option<f64> {
    let e = 2.0 - variance_power(fam);
    (power_log_link(fam) && e != 0.0 && e.is_finite()).then_some(e)
}
