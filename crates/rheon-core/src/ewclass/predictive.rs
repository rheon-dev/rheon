//! The classes' posterior predictive densities, which `ew_class` scores a
//! row by (the parent module's docs state them).
//!
//! A class's Gaussian at its running moments takes them for the truth. While
//! the class holds few rows its matrix has next to no spread in some
//! direction, and the density is confident to tens of nats in either sense.
//! The predictive density is the Gaussian averaged over the means and
//! covariances the class's rows leave open: a multivariate Student t, wide
//! while they are few and the Gaussian once they are many, with nothing that
//! switches between.
//!
//! For a block of dimension `d` (`"full"`: `d = k`; `"diag"`: `d = 1`, a
//! feature at a time, so the two agree at `k = 1`) the prior is flat on the
//! class's mean and an inverse-Wishart on its covariance, of `ν₀ = 2d + 1`
//! degrees of freedom and scale matrix `Ψ₀ = h τ_c P`, `h = d + 2`. The
//! predictive of a class of `n` rows and scatter `n M_c` is then a t of
//! `ν = ν₀ + n − d = n + d + 1` degrees and scale matrix
//! `(n M_c + h τ_c P) / ν · (1 + 1/n)`. The two constants say two things:
//!
//! - The scale matrix is what a log score reads, and it is unbiased. The `n`
//!   rows about their own mean hold `(n − 1) Σ` of scatter on average, so for
//!   a class like the pool (`τ_c P = Σ`) the sum averages `(n − 1 + h) Σ`,
//!   which is `ν Σ` when `ν = n + h − 1`. One row, which shows no scatter,
//!   predicts the next at the scale `2 τ_c P`.
//! - The weight is the least that leaves a class of one row a finite
//!   variance: its `ν` is `h`, which must pass 2, so `h = 3` at one feature,
//!   and each further feature, one more direction for the matrix to hold,
//!   adds a row.
//!
//! `ν` has to grow with `d` as `h` does. At the least whole `ν₀` whose prior
//! has a mean, `d + 2`, `ν` is `n + 2` whatever `d`, and the scale comes out
//! `(n + d + 1) / (n + 2)` times too wide: a class of few rows loses its own
//! rows to the older classes until it holds several times `d` of them.
//!
//! `P` is the classes' pooled covariance, debiased: each class's moments
//! divide its scatter by its weight, so the pool averages `(N − means) / N`
//! of `Σ`, and `N / max(N − means, 1)` takes that out. It is itself read
//! under `h` rows of prior at its own diagonal, so that the stream's early
//! rows are read as features with no covariance shown yet, in whatever units
//! they come. `τ_c` is the class's mean variance against the pool's, with 3
//! rows of prior at 1 on its log ([`centre_scale`]), so that a class much
//! tighter than the others is not swamped by them.
//!
//! Under `"tied"` the classes share one pooled matrix, and the prior is the
//! weakest with a finite mean, `ν₀ = k + 2` (`h = k + 2`,
//! `ν = N − means + 3`). Its centre is that matrix's own diagonal, read from
//! the same rows, so it brings no knowledge that would be worth more degrees;
//! and the width it leaves is every class's alike, so it favours none and only
//! tempers the first rows' probabilities. The conjugate posterior and its
//! predictive are those of Murphy (2007), *Conjugate Bayesian analysis of the
//! Gaussian distribution*, sections 8 and 9.
//!
//! A declared class no row has carried has no density: it is given its share
//! exactly, as if its rows were drawn as the seen classes' are.

use super::*;

/// The rows of prior behind the log of a class's size `τ_c` ([`centre_scale`]).
const SCALE_PRIOR_ROWS: f64 = 3.0;

/// The rows the prior on a class's covariance is worth in dimension `d`: the
/// `h` of its scale matrix `h τ_c P`.
fn prior_rows(d: usize) -> f64 {
    d as f64 + 2.0
}

/// The prior rows of the shared (`"tied"`) matrix's shrinkage toward its own
/// diagonal, under the weakest finite-mean inverse-Wishart prior `ν₀ = d + 2`.
fn tied_prior_rows(d: usize) -> f64 {
    d as f64 + 2.0
}

/// The predictive's degrees of freedom at `n` rows about `means` estimated
/// means in dimension `d`, under a prior of `2d + 1`: `n − means + d + 2`, at
/// least the `d + 2` of a class of one row.
fn dof(n: f64, means: f64, d: usize) -> f64 {
    let one_row = d as f64 + 2.0;
    (n - means + one_row).max(one_row)
}

/// The shared (`"tied"`) predictive's degrees of freedom at `n` rows about
/// `means` estimated means under `W⁻¹(·, d + 2)`: `n − means + 3`, at least 3.
fn tied_dof(n: f64, means: f64) -> f64 {
    (n - means + 3.0).max(3.0)
}

/// The prior's centre as a multiple of the pooled matrix, `τ`: the class's
/// size `t`, its mean variance over the pool's, read under a prior on its log.
/// `τ = e^u` at the mode `u` of the log size's likelihood from the class's own
/// scatter of `n` rows, `−((n − 1) u + n t e^−u) / 2`, and a normal prior at 0
/// that holds [`SCALE_PRIOR_ROWS`] rows' information (a row's on a log variance
/// is 1/2), `−(3/4) u²`:
///
/// ```text
/// n t e^−u − (n − 1) − 3 u = 0
/// ```
///
/// On the log, 3 rows weigh the same on a class 30 times tighter than the pool
/// as on one 30 times wider. On the size itself they add 3 rows of the pool's
/// scatter, and no class is then read as tighter than `3 / (n + 2)` of it.
///
/// The left side falls in `u`, so there is one root. With `v = u + (n − 1)/3`
/// it is `v + ln v = ln(n t / 3) + (n − 1)/3`, whose left side is concave and
/// rises, so Newton's steps from below the root rise to it. They stop at the
/// rounding floor: at a step whose square, which bounds what is left, is under
/// the rounding of `v`, or at one that does not rise. Then `n t e^−u = 3 v`
/// gives `τ` with no exponential. At `t = 0`, rows all alike, the root is
/// `v = 0` and `τ = e^(−(n − 1)/3)`, and next to it `τ` is that to the
/// rounding.
pub(super) fn centre_scale(n: f64, t: f64) -> f64 {
    let shift = (n - 1.0) / SCALE_PRIOR_ROWS;
    // A class that has decayed to next to nothing of the total can have a `t`
    // past every double.
    let scatter = (n / SCALE_PRIOR_ROWS * t).min(f64::MAX);
    let level = scatter.ln() + shift;
    // Where `e^level` is under half the rounding of 1 (`2^-53 = e^-36.7`) the
    // solve can add nothing to it: `v = e^level (1 − e^level + ...)`, which is
    // `e^level` in doubles. So `τ` is its limit at `t = 0`. A root among the
    // smallest doubles is not to be stepped to, since `v + v step` there
    // rounds back to `v`. Above, `v` is over `e^-38`, and a step that does
    // not end the loop is over 1e-8 of it: `v` rises at every one, and the
    // loop ends.
    if level < -37.0 {
        return (-shift).exp();
    }
    // Below the root: `v = level − ln v` with `v <= level` where `level > 1`,
    // and `v e^v = w` with `e^v <= 1 + w` everywhere.
    let mut v = if level > 1.0 {
        level - level.ln()
    } else {
        let w = level.exp();
        w / (1.0 + w)
    };
    loop {
        let step = (level - v - v.ln()) / (v + 1.0);
        let rises = step > 0.0;
        // A NaN does not rise either.
        if !rises {
            break;
        }
        let left = step * step / (2.0 * (v + 1.0));
        v += v * step;
        if left < 0.5 * f64::EPSILON {
            break;
        }
    }
    scatter / v
}

/// What the `k`-variate t of `nu` degrees of freedom has in its log density
/// over the Gaussian's: `ln Γ((ν+k)/2) − ln Γ(ν/2) − (k/2) ln(ν/2)`, 0 as
/// `ν → ∞`. Taken as the ratio of the two gammas, a product of `k/2` factors
/// near 1 (and half a step for an odd `k`), since their difference keeps no
/// digit where `ν` is large.
pub(super) fn t_constant(nu: f64, k: usize) -> f64 {
    let (mut sum, odd) = match k % 2 {
        1 => (half_step(0.5 * nu), 1.0),
        _ => (0.0, 0.0),
    };
    let mut product = 1.0;
    for j in 0..k / 2 {
        product *= 1.0 + (2.0 * j as f64 + odd) / nu;
        if product > 1e200 {
            #[cfg(test)]
            costs::split();
            sum += product.ln();
            product = 1.0;
        }
    }
    sum + product.ln()
}

/// `ln Γ(z + ½) − ln Γ(z) − ½ ln z`, for `z` of 1 and up: its asymptotic
/// series from 16 on, where the first term left out is under `3e-16`, and
/// below that the ratio stepped up to there.
fn half_step(z: f64) -> f64 {
    let (mut at, mut ratio) = (z, 1.0);
    while at < 16.0 {
        ratio *= at / (at + 0.5);
        at += 1.0;
    }
    let r = 1.0 / at;
    let r2 = r * r;
    let series = r
        * (-1.0 / 8.0
            + r2 * (1.0 / 192.0
                + r2 * (-1.0 / 640.0 + r2 * (17.0 / 14_336.0 - r2 * 31.0 / 18_432.0))));
    series + (ratio * (at / z).sqrt()).ln()
}

/// The log density, less the Gaussian's `−(k/2) ln 2π`, of a `k`-variate t of
/// `nu` degrees of freedom and scale matrix `s A`, where `ln det A` is
/// `log_det` and the row's quadratic form in `A⁻¹` is `q`; `constant` is
/// [`t_constant`].
fn t_log_density(q: f64, log_det: f64, s: f64, nu: f64, k: usize, constant: f64) -> f64 {
    let k = k as f64;
    constant - 0.5 * (log_det + k * s.ln()) - 0.5 * (nu + k) * (q / (s * nu)).ln_1p()
}

impl EwClass {
    /// Whether a row is scored by the predictive densities: always, but
    /// under a discrete likelihood, and under `reg_param` or `var_smoothing`,
    /// which are scikit-learn's estimators and so its Gaussians.
    pub(super) fn is_predictive(&self) -> bool {
        self.opts.as_ref().is_none_or(|o| {
            o.naive_bayes.is_none() && o.reg_param.is_none() && o.var_smoothing.is_none()
        })
    }

    /// Each class's rows as Kish counts them, into `of`, and all of them
    /// together, the labelled rows' size `(Σ W_c)² / Σ Q_c`: sizes, not
    /// weights, so a factor on every weight moves none. A class whose moments
    /// keep no sum of squares counts its weight as rows, one at the least.
    fn sizes(
        (classes, diag): (&[EwCov], &[EwCovDiag]),
        weights: &[f64],
        total: f64,
        of: &mut Vec<f64>,
    ) -> f64 {
        // One row's size rounds to either side of 1.
        let size = |w: f64, kish: Option<f64>| match kish {
            _ if w <= 0.0 => 0.0,
            Some(n) if n.is_finite() => n.max(1.0),
            _ => w.max(1.0),
        };
        of.clear();
        of.extend((classes.iter()).map(|c| size(c.n_eff(), c.n_kish())));
        of.extend(diag.iter().map(|c| size(c.n_eff(), c.n_kish())));
        // `1/N = Σ π_c² / n_c`: the squares over the squared total.
        let inverse: f64 = (weights.iter().zip(of.iter()))
            .filter(|(w, _)| **w > 0.0)
            .map(|(w, n)| (w / total) * (w / total) / n)
            .sum();
        1.0 / inverse
    }

    /// Each class's log score of `x` into `ell`: its log share and its log
    /// predictive density. `false` where a matrix cannot be factorized.
    ///
    /// Every matrix is formed at every row: under decay the shares' last bits
    /// move with no row learned, so a factor kept from an earlier row would
    /// not be the one a loaded state forms.
    pub(super) fn predictive_scores(
        &self,
        x: &[f64],
        (classes, diag): (&[EwCov], &[EwCovDiag]),
        weights: &[f64],
        total: f64,
        (shared, sizes, delta, shrunk, quad): (
            &mut SharedWork,
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut QuadWork,
        ),
        ell: &mut [f64],
    ) -> bool {
        let k = self.cfg.n_features;
        let n_all = Self::sizes((classes, diag), weights, total, sizes);
        let priors = self.opts.as_ref().and_then(|o| o.priors.as_deref());
        // One row's weight is spread over the classes before any comes.
        let each = 1.0 / weights.len() as f64;
        for (c, l) in ell.iter_mut().enumerate() {
            *l = match priors {
                Some(ps) => ps[c].ln(),
                None => ((n_all * (weights[c] / total) + each) / (n_all + 1.0)).ln(),
            };
        }
        let SharedWork {
            m,
            seen,
            deltas: pooled,
            forms: spread,
            factor,
        } = shared;
        seen.clear();
        seen.extend((0..weights.len()).filter(|&c| weights[c] > 0.0));
        // The row's deviation from each class's mean, a class a run, and the
        // pool's variances, the ridges left out.
        let nc = weights.len();
        delta.clear();
        delta.resize(k * nc, 0.0);
        spread.clear();
        spread.resize(k, 0.0);
        let variance = |c: usize, i: usize| match classes.get(c) {
            Some(cov) => cov.comoments().packed()[crate::ewcov::row_at(i) + i],
            None => diag[c].var(i),
        };
        for &c in seen.iter() {
            let pi = weights[c] / total;
            let (hi, lo) = match classes.get(c) {
                Some(cov) => (cov.means(), cov.means_lo()),
                None => (diag[c].means(), diag[c].means_lo()),
            };
            let own = delta[c * k..(c + 1) * k].iter_mut();
            for ((d, xi), (h, l)) in own.zip(x).zip(hi.iter().zip(lo)) {
                *d = crate::comp::dev(*xi, *h, *l);
            }
            for (i, v) in spread.iter_mut().enumerate() {
                *v += pi * variance(c, i);
            }
        }
        // The class's mean variance over the pool's, over the features that
        // vary at all.
        let centre = |c: usize| {
            let (mut sum, mut count) = (0.0, 0.0);
            for (i, v) in spread.iter().enumerate().filter(|(_, v)| **v > 0.0) {
                sum += variance(c, i) / v;
                count += 1.0;
            }
            match count > 0.0 {
                true => centre_scale(sizes[c], sum / count),
                false => 1.0,
            }
        };
        // The scale's part from the mean's own error.
        let widened = |n: f64| 1.0 + 1.0 / n;
        // The means estimated, in rows of all the classes'.
        let means: f64 = (seen.iter())
            .map(|&c| weights[c] / total * (n_all / sizes[c]))
            .sum();
        // Each class's running scatter `M_c` divides by `W_c` (biased MLE,
        // `E[Σ π_c M_c] = (N − means) / N · Σ`). Scaling the pooled scatter
        // used as a prior target `P` by `N / max(N − means, 1)` keeps `E[P] = Σ`
        // so young classes are not under-dispersed on the stream's first rows.
        let debias = n_all / (n_all - means).max(1.0);

        if self.cfg.covariance == Covariance::Diagonal {
            let ridge = |c: usize| self.cfg.precision_prior * diag[c].precision_scale();
            pooled.clear();
            pooled.resize(k, 0.0);
            for &c in seen.iter() {
                let (pi, r) = (weights[c] / total, ridge(c));
                for (i, p) in pooled.iter_mut().enumerate() {
                    *p += pi * (diag[c].var(i) * debias + r);
                }
            }
            for &c in seen.iter() {
                let (n, r) = (sizes[c], ridge(c));
                let (h, nu) = (prior_rows(1) * centre(c), dof(n, 1.0, 1));
                let (own, prior) = (n / (n + h), h / (n + h));
                let var = |i: usize| own * (diag[c].var(i) + r) + prior * pooled[i];
                let s = (n + h) / nu * widened(n);
                match features_log_density(&delta[c * k..(c + 1) * k], var, s, nu) {
                    Some(density) => ell[c] += density,
                    None => return false,
                }
            }
            share_unseen(weights, priors, ell);
            return true;
        }

        // The pooled matrix is `Σ π_c (scale * C_c + r_c I)`, its lower
        // triangle, then read toward its own diagonal under `h` rows of
        // prior: the diagonal stays.
        let row_at = crate::ewcov::row_at;
        if self.cfg.covariance == Covariance::Shared {
            // In a square, which the pooled shrinkage and the factorization
            // read.
            let h = tied_prior_rows(k);
            let square = |i: usize| i * k;
            pooled.clear();
            pooled.resize(k * k, 0.0);
            self.pool_into(pooled, square, seen, weights, total, classes, 1.0);
            if self.cfg.shrinkage.is_some() {
                self.shrink_pooled(pooled, seen, weights, total, classes, shrunk);
            }
            scale_below_diagonal(pooled, square, k, n_all / (n_all + h));
            let Some(f) = factor.factor(pooled, k) else {
                return false;
            };
            let nu = tied_dof(n_all, means);
            let (constant, log_det) = (t_constant(nu, k), f.log_det());
            // Every class's form from one solve.
            f.quad_forms_into(delta, k, nc, quad, m);
            for &c in seen.iter() {
                let s = (n_all + h) / nu * widened(sizes[c]);
                ell[c] += t_log_density(m[c], log_det, s, nu, k, constant);
            }
            factor.give(f);
            share_unseen(weights, priors, ell);
            return true;
        }
        // Packed row by row, as each class's co-moments are kept, so a
        // class's blend is one pass over both.
        let h = prior_rows(k);
        pooled.clear();
        pooled.resize(row_at(k), 0.0);
        self.pool_into(pooled, row_at, seen, weights, total, classes, debias);
        scale_below_diagonal(pooled, row_at, k, n_all / (n_all + h));
        for &c in seen.iter() {
            // The class's rows and the prior's, `(n_c M_c + h τ_c P)` over
            // `n_c + h τ_c`.
            let n = sizes[c];
            let (h, nu) = (h * centre(c), dof(n, 1.0, k));
            let (own, prior) = (n / (n + h), h / (n + h));
            let cl = if self.shrunk_class(c, &classes[c], shrunk) {
                shrunk.as_slice()
            } else {
                classes[c].comoments().packed()
            };
            blend_into(own, cl, prior, pooled, m);
            let ridge = own * self.class_ridge(&classes[c]);
            let Some(f) = factor.factor_ridged(m, ridge, k) else {
                return false;
            };
            let s = (n + h) / nu * widened(n);
            let q = f.quad_form(&delta[c * k..(c + 1) * k], quad);
            ell[c] += t_log_density(q, f.log_det(), s, nu, k, t_constant(nu, k));
            factor.give(f);
        }
        share_unseen(weights, priors, ell);
        true
    }

    /// Adds `π_c (scale * C_c + r_c I)` of each class of `seen` into the lower
    /// triangle of `m`, whose row `i` starts at `start(i)`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn pool_into(
        &self,
        m: &mut [f64],
        start: impl Fn(usize) -> usize,
        seen: &[usize],
        weights: &[f64],
        total: f64,
        classes: &[EwCov],
        scale: f64,
    ) {
        let k = self.cfg.n_features;
        for &c in seen {
            let pi = weights[c] / total;
            let ridge = self.class_ridge(&classes[c]);
            let cl = classes[c].comoments().packed();
            for i in 0..k {
                let (at, into) = (crate::ewcov::row_at(i), start(i));
                for (p, v) in m[into..into + i].iter_mut().zip(&cl[at..at + i]) {
                    *p += pi * (v * scale);
                }
                // One term a class, so two classes add alike in either order.
                m[into + i] += pi * (cl[at + i] * scale + ridge);
            }
        }
    }
}

/// `m`'s entries below the diagonal by `by`, its row `i` starting at
/// `start(i)`.
#[inline(always)]
fn scale_below_diagonal(m: &mut [f64], start: impl Fn(usize) -> usize, k: usize, by: f64) {
    for i in 0..k {
        let into = start(i);
        for p in &mut m[into..into + i] {
            *p *= by;
        }
    }
}

/// `own * A + prior * B` into `out`, of two lower triangles packed row by
/// row: a class's rows and the prior's, before the ridge
/// ([`FactorWork::factor_ridged`] adds that).
#[inline(always)]
fn blend_into(own: f64, a: &[f64], prior: f64, b: &[f64], out: &mut Vec<f64>) {
    debug_assert_eq!(a.len(), b.len());
    out.clear();
    out.extend(a.iter().zip(b).map(|(a, b)| own * a + prior * b));
}

#[cfg(test)]
thread_local! {
    /// The rows [`share_unseen`] has formed a mixture for.
    pub(super) static MIXTURES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The densities of independent features that climbed the jitter ladder.
    pub(super) static LADDERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The times [`features_log_density`] has taken a log to keep its
    /// product of variances, or of tail terms, inside the doubles.
    pub(super) static PRODUCTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static TAILS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Gives each class of no weight, whose `ell` holds its log share alone, the
/// density of the seen classes' mixture, so that its probability is its share
/// whatever the row. `ell` of a seen class is its log share and density.
fn share_unseen(weights: &[f64], priors: Option<&[f64]>, ell: &mut [f64]) {
    if weights.iter().all(|w| *w > 0.0) {
        return;
    }
    #[cfg(test)]
    MIXTURES.with(|n| n.set(n.get() + 1));
    let seen = || weights.iter().enumerate().filter(|(_, w)| **w > 0.0);
    // Under fixed `priors` (validated within 1e-6 of 1, or with tiny seen
    // shares such as 1e-17), summing `ps[c]` over seen classes directly avoids
    // `(1 - unseen)` cancelling to `<= 0` or absorbing the validation
    // tolerance. Without fixed priors, `unseen <= (C - 1) / (2 C) < 0.5`.
    let seen_share: f64 = match priors {
        Some(ps) => seen().map(|(c, _)| ps[c]).sum(),
        None => {
            let unseen: f64 = (ell.iter().zip(weights))
                .filter(|(_, w)| **w <= 0.0)
                .map(|(l, _)| l.exp())
                .sum();
            1.0 - unseen
        }
    };
    // A NaN goes on to every class, and is refused by the caller.
    let top = seen().fold(f64::NEG_INFINITY, |t, (c, _)| match ell[c] {
        l if l > t || l.is_nan() => l,
        _ => t,
    });
    let sum: f64 = seen().map(|(c, _)| (ell[c] - top).exp()).sum();
    let mixture = top + sum.ln() - seen_share.ln();
    for (l, _) in ell.iter_mut().zip(weights).filter(|(_, w)| **w <= 0.0) {
        *l += mixture;
    }
}

/// The log density, less the Gaussian's constant, of independent features,
/// each a univariate t of `nu` degrees of freedom at `delta` from its centre
/// and of scale `s` times its variance; `None` where no jitter of the ladder
/// makes every variance positive, as where one is not a number.
///
/// Its two sums of logs are each the log of a product, the second kept as
/// the product less 1, which keeps its digits where every term is near 0.
pub(super) fn features_log_density(
    delta: &[f64],
    var: impl Fn(usize) -> f64,
    s: f64,
    nu: f64,
) -> Option<f64> {
    let k = delta.len();
    let scale = 1.0 / (s * nu);
    // Each variance is read once where every one is positive, which needs no
    // jitter; the rungs of the ladder are read only where one is not.
    let (log_det, tail) = match features_logs(delta, &var, 0.0, scale) {
        Some(logs) => logs,
        None => {
            #[cfg(test)]
            LADDERS.with(|n| n.set(n.get() + 1));
            let jitter = crate::solve::diagonal_jitter(k, &var)?;
            features_logs(delta, &var, jitter, scale)?
        }
    };
    let each = t_constant(nu, 1) - 0.5 * s.ln();
    Some(k as f64 * each - 0.5 * log_det - 0.5 * (nu + 1.0) * tail)
}

/// The two sums of logs behind [`features_log_density`], with `jitter` on
/// every variance: the log of the variances' product and of the tail terms'.
/// `None` at the first jittered variance that is not above 0.
#[inline(always)]
fn features_logs(
    delta: &[f64],
    var: &impl Fn(usize) -> f64,
    jitter: f64,
    scale: f64,
) -> Option<(f64, f64)> {
    let (mut log_det, mut det) = (0.0, 1.0_f64);
    let (mut tail, mut over) = (0.0, 0.0_f64);
    for (i, d) in delta.iter().enumerate() {
        let v = var(i) + jitter;
        let positive = v > 0.0;
        if !positive {
            return None;
        }
        let term = d * (d / v) * scale;
        // Taken out before a factor carries either product past the doubles.
        if !(1e-100..1e100).contains(&v) || !(1e-100..1e100).contains(&(det * v)) {
            #[cfg(test)]
            PRODUCTS.with(|n| n.set(n.get() + 1));
            log_det += det.ln() + v.ln();
            det = 1.0;
        } else {
            det *= v;
        }
        if term > 1e100 || over > 1e100 {
            #[cfg(test)]
            TAILS.with(|n| n.set(n.get() + 1));
            tail += over.ln_1p() + term.ln_1p();
            over = 0.0;
        } else {
            over += term + over * term;
        }
    }
    log_det += det.ln();
    tail += over.ln_1p();
    Some((log_det, tail))
}
/// How often [`t_constant`]'s product was taken into the sum early, for the
/// test that holds its logs to a few.
#[cfg(test)]
pub(super) mod costs {
    use std::cell::Cell;

    thread_local!(static SPLITS: Cell<u32> = const { Cell::new(0) });

    pub(super) fn split() {
        SPLITS.with(|c| c.set(c.get() + 1));
    }

    pub(super) fn take() -> u32 {
        SPLITS.with(|c| c.replace(0))
    }
}

#[cfg(test)]
#[path = "predictive_value_tests.rs"]
mod predictive_value_tests;

#[cfg(test)]
#[path = "share_unseen_tests.rs"]
mod share_unseen_tests;
