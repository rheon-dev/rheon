//! The EM statistics of [`super::DynamicFactor`] and the M-step that reads
//! them: decayed sums of each learned row's expectation, taken under the
//! parameters the row was filtered at, and the parameters that maximize the
//! expected complete-data likelihood they define.
//!
//! # The level
//!
//! Write the factors about a level `c`, `f = c + g` with `g` reverting to 0:
//! `y = (μ + Λ c) + Λ g`, and `g`'s VAR is `f`'s with the constant `d = (I −
//! A(1)) c`. The series' own levels `μ + Λ c` are known to `σ / √T`. The
//! split of the level between `μ` and `c` is seen only through `d`, the
//! factors' pull toward their mean, so `c` is known to `1 / ((1 − φ) √T)`
//! and at a unit root, where `d = 0` for every `c`, not at all. The one-step
//! forecast reads `c` only through `d` too. So the level is a coordinate,
//! which the data barely fix and the forecast does not need, and the rule
//! here is: **the filter's 0 is the factors' weighted mean over the learned
//! rows**, put there by every M-step, in the statistics, the filter, the
//! smoother's ring and the intercepts at once.
//!
//! Without that step an M-step that takes `μ_i` as the series' mean and
//! regresses on the factors through the origin solves `y − ȳ = λ f` where
//! the likelihood asks for `y − ȳ = λ (f − f̄)`. A persistent factor's mean
//! over any stream is far from 0, so the loading shrinks by `var(f) /
//! (var(f) + f̄²)`, the rest goes to the noise variance, the filter follows
//! the factor less, and the next statistics are worse. On eight series and
//! one factor of coefficient 0.98 the one-step squared error was 1.07 to
//! 1.34 times that of the filter at the true parameters; it is 1.001 times
//! with the level moved.
//!
//! # The statistics
//!
//! Shared: `S`, the Gram of `z = [1, α_t]` with the filtered covariance on
//! its `α` block (`S ← λ S + w E[z zᵀ]`), its corner the weight `V`. Per
//! series, over the rows that observed it, about their own weighted means
//! (West's update, so no sum holds a level's square):
//!
//! ```text
//! V' = V_i + w,   g = V_i / V'          (g = 1, the means held at 0, without an intercept)
//! dy = y_i − ȳ_i,   df = a_f − f̄_i
//! ȳ_i += (w / V') dy,   f̄_i += (w / V') df
//! C_i += w g dy df,   M_i += w g dy²,   G_i += w g df dfᵀ + w P_ff
//! R_i += w e_i²,      H_i += w h_i
//! ```
//!
//! `e_i = y_i − μ_i − λ_iᵀ a_f` is the residual after the row's update and
//! `h_i = λ_iᵀ P_ff λ_i / σ²_i`, held to `[0, 1]`, the series' leverage: the
//! share of its own observation in its fitted value, so `e_i / (1 − h_i)` is
//! the error of predicting `y_i` from the other series and the past.
//!
//! Each series keeps its own `G_i`, since the regression is over its own
//! rows. One Gram for all, scaled to the series' weight, is exact only on a
//! panel with no null: with a series that enters at row 4,000 and one that
//! leaves at 2,000 it cost up to 43% of the one-step error.
//!
//! # The M-step
//!
//! ```text
//! δ   = S_f / V,   S ← S with every factor and lag less δ        (0 without an intercept)
//! A   = S_fx S_xx⁻¹
//! Q   = (S_ff − A S_fxᵀ) / V,   C Cᵀ = Q
//! λ_i = G_i⁻¹ C_i,   μ_i = ȳ_i − λ_iᵀ (f̄_i − δ)
//! σ²_i = R_i / (V_i − H_i)                                   where V_i − H_i > 0
//!      = (M_i − λ_iᵀ C_i) / V_i                              otherwise
//!        at least 10⁻⁸ of the series' variance M_i / V_i
//! λ_i ← Cᵀ λ_i,   A_l ← C⁻¹ A_l C
//! ```
//!
//! with `S_f`, `S_ff` the factors' sum and second moments (the `f_t` row and
//! block of `S`), `S_fx` and `S_xx` the blocks of `f_t` against `x_t =
//! [f_{t−1} … f_{t−p}]` and of `x_t` against itself. `(μ_i, λ_i)` is the
//! weighted regression of `y_i` on `[1, f_t]`, the joint maximizer.
//!
//! The variance. At the true parameters `E[e_i²] = σ²_i (1 − h_i)`, so the
//! score for `σ²_i` is 0 at `R_i / (V_i − H_i)`. EM's own step, the second
//! form, goes to that root at the rate of the mean leverage, which tends to
//! 1 as the variance tends to 0: a variance of 0, with a factor equal to
//! that one series (a Heywood case), is a point it never leaves. The root
//! multiplies the variance by the squared leave-one-out error observed over
//! the one claimed, so a variance too small grows however small it is.
//! `V_i − H_i` is the series' residual degrees of freedom. A row filtered at
//! a variance of 0 has no residual of its own and counts a leverage of 1,
//! the limit.
//!
//! The last line is the parameter expansion (Liu, Rubin and Wu 1998): `Q`
//! estimated as if free and the factors rotated back to `Q = I`, an exact
//! change of coordinates that leaves the likelihood where it was. With `Q`
//! held at `I` instead, the factors' scale can move only through `Λ`, and EM
//! crept: on 8 series, 2 factors and 1,280 rows of independent series it
//! stopped by its tolerance 214 nats below the independent model the factor
//! model nests.
//!
//! The step is all or nothing. The shift moves the factors toward their mean
//! while the standing `μ` belongs to the old origin, and only the new `μ`
//! makes the pair consistent, so a row whose VAR is refused moves neither:
//! moved alone on a random walk, whose VAR is refused on up to a third of
//! the rows, the origin cost up to 13.5% of the one-step error. A series whose
//! rows cannot give a regression (no weight, or a `G_i` with no Cholesky
//! factor by the pivot rule) keeps the fit it has, written in the new
//! coordinates: `μ_i + λ_iᵀ f` is the same function of the factors.
//!
//! # A long step
//!
//! Decay scales every sum alike, so it leaves the fit and takes its weight.
//! Taken whole over a long gap it leaves nothing of the sums, and the row
//! after the gap brings to `G_i` its filtered covariance at full weight and
//! to `C_i`, about means it sets itself, nothing: `λ_i = G_i⁻¹ C_i` falls to
//! about `2^-g` of itself over `g` half-lives. The filter at loadings near 0
//! reads no factor, so the next rows bring none back: 0 is EM's fixed point.
//! At a half-life of 50 rows the error over the 250 rows from the fiftieth
//! after a gap of 60 half-lives was 2.4 times the true filter's, and after
//! one of 200 the loadings never returned. So a step's decay stops:
//!
//! ```text
//! λ ← max(λ, f),   f the root of  (f V + w)² = k (f² V₂ + w²)
//! k = min(K, V² / V₂),   K = max(q + 1, r p + 1)
//! ```
//!
//! with `w` the row's weight and `V₂` the sum of squared weights: Kish's
//! count of the rows held, the new one in it, falls no lower than `K`, the
//! count a start is first tried on, or than it already is. Many old rows then
//! weigh `√K − 1` of the new one together (0.73 for one factor), enough that
//! the fit is continued and not started over, and a few new rows outweigh
//! them. The
//! second term of `k` leaves a memory shorter than `K` rows the one it has:
//! on an even clock at equal weights `f` is then `λ` itself.
//!
//! # One wild value
//!
//! A regression on a constant and the factors leaves a series no more than
//! its spread about its own mean, so a step taken holds
//!
//! ```text
//! R_i ← min(R_i, M_i)       where  V₂ᵢ / V_i ≤ H_i   (always, without an intercept)
//! ```
//!
//! Where the factors follow one value of 10⁶ on one series, that series'
//! residuals on the rows after it, each at the loadings of its own row, add
//! to more than its spread, and the variance they claim kept the panel's fit
//! wrong for some 30 half-lives. The condition compares like with like: `M_i`
//! has `V_i − V₂ᵢ / V_i` degrees of freedom (its mean takes one row, in
//! Kish's rows) and `R_i` has `V_i − H_i`, and the bound is read only once
//! the spread has as many. A series back after a long absence has a spread
//! near 0 on its first rows; held to that, its variance fell to 1e-5 of the
//! truth and the filter followed its noise, at up to 2.7 times the true
//! filter's error on the other series over the next ten rows. On clean
//! streams the bound was never met.

use super::filter::{Params, Shape};
use super::lin;
use serde::{Deserialize, Serialize};

/// The floor of an idiosyncratic variance, as a share of the series'
/// variance: where the factors explain a series exactly, the filter would
/// read a variance of 0 as an exact observation and divide by it.
pub const VARIANCE_FLOOR: f64 = 1e-8;

/// The decayed sums the M-step reads (the module docs' names beside each).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Stats {
    /// `S`, `(m + 1)²`: the Gram of `[1, α_t]`, its corner the weight `V`.
    pub aa: Vec<f64>,
    /// `V_i`: each series' weight of the rows it was observed on.
    pub vi: Vec<f64>,
    /// `ȳ_i`: its weighted mean over them.
    pub ybar: Vec<f64>,
    /// `f̄_i`, `n x r`: the factors' weighted mean over them.
    pub fbar: Vec<f64>,
    /// `C_i`, `n x r`: `y_i` against the factors, about the two means.
    pub cyf: Vec<f64>,
    /// `M_i`: `y_i`'s sum of squares about its mean.
    pub myy: Vec<f64>,
    /// `G_i`, `n x r (r + 1) / 2`: the factors' Gram about their mean, the
    /// lower triangle a row at a time.
    pub gff: Vec<f64>,
    /// `R_i`: the squared residuals after each row's update.
    pub rss: Vec<f64>,
    /// `H_i`: the leverages.
    pub lev: Vec<f64>,
    /// `V₂`: the rows' squared weights, each at the square of its decay, so
    /// that `V² / V₂` is Kish's count of the rows held.
    pub sq: f64,
    /// `V₂ᵢ`: the same sum over the rows that observed each series.
    pub sqi: Vec<f64>,
}

/// The numbers of a packed `r x r` lower triangle.
pub fn tri(r: usize) -> usize {
    r * (r + 1) / 2
}

/// The M-step's working space and its result, before the caller commits it.
#[derive(Debug, Clone, Default)]
pub struct Work {
    /// `δ`, the factors' weighted mean, `r`.
    pub delta: Vec<f64>,
    /// `S` about the new origin.
    aa: Vec<f64>,
    /// The parameters of the step.
    pub next: Params,
    /// The rotation to `Q = I`.
    pub rot: Rotation,
    sxx: Vec<f64>,
    l: Vec<f64>,
    q: Vec<f64>,
    c: Vec<f64>,
    tri: Vec<f64>,
    coef: Vec<f64>,
}

/// `$body` with `$r` a constant for the few factors most panels have, so its
/// loops over them unroll, and as it is for more.
macro_rules! at_rank {
    ($r:ident, $body:expr) => {
        match $r {
            1 => {
                let $r = 1usize;
                $body
            }
            2 => {
                let $r = 2usize;
                $body
            }
            3 => {
                let $r = 3usize;
                $body
            }
            4 => {
                let $r = 4usize;
                $body
            }
            5 => {
                let $r = 5usize;
                $body
            }
            _ => $body,
        }
    };
}

impl Stats {
    pub fn new(s: &Shape) -> Self {
        Self {
            aa: vec![0.0; (s.m + 1) * (s.m + 1)],
            vi: vec![0.0; s.n],
            ybar: vec![0.0; s.n],
            fbar: vec![0.0; s.n * s.r],
            cyf: vec![0.0; s.n * s.r],
            myy: vec![0.0; s.n],
            gff: vec![0.0; s.n * tri(s.r)],
            rss: vec![0.0; s.n],
            lev: vec![0.0; s.n],
            sq: 0.0,
            sqi: vec![0.0; s.n],
        }
    }

    pub fn shaped(&self, s: &Shape) -> bool {
        self.aa.len() == (s.m + 1) * (s.m + 1)
            && [
                &self.vi, &self.ybar, &self.myy, &self.rss, &self.lev, &self.sqi,
            ]
            .iter()
            .all(|v| v.len() == s.n)
            && self.fbar.len() == s.n * s.r
            && self.cyf.len() == s.n * s.r
            && self.gff.len() == s.n * tri(s.r)
    }

    /// Every sum times `lam`; the means are ratios of sums and stay.
    pub fn decay(&mut self, lam: f64) {
        if lam == 1.0 {
            return;
        }
        for sum in [
            &mut self.aa,
            &mut self.vi,
            &mut self.cyf,
            &mut self.myy,
            &mut self.gff,
            &mut self.rss,
            &mut self.lev,
        ] {
            sum.iter_mut().for_each(|v| *v *= lam);
        }
        let square = lam * lam;
        self.sq *= square;
        self.sqi.iter_mut().for_each(|v| *v *= square);
    }

    /// The decay a step of `lam` takes before a row of weight `w`: `lam`, or
    /// more where the statistics with that row in would then count, by
    /// Kish's measure, fewer rows than `floor` and fewer than they do now
    /// (the module docs, *A long step*).
    pub fn step_decay(&self, lam: f64, w: f64, floor: f64) -> f64 {
        let (v, sq) = (self.aa.first().copied().unwrap_or(0.0), self.sq);
        // `f²` alone underflows under 1e-162, where `f² V₂` need not.
        let count = |f: f64| (f * v + w).powi(2) / (f * (f * sq) + w * w);
        if lam == 1.0 || !lin::gt(sq, 0.0) || count(lam) >= floor {
            return lam;
        }
        #[cfg(test)]
        ROOTS.with(|c| c.set(c.get() + 1));
        let k = floor.min(v * v / sq);
        // (f V + w)² = k (f² V₂ + w²), its positive root with no difference
        // of like numbers in it.
        let root = (v * v + (k - 1.0) * (v * v - k * sq).max(0.0)).sqrt();
        lam.max((k - 1.0) * w / (v + root)).min(1.0)
    }

    /// Add one row at weight `w > 0`: its series `y` (NaN where not
    /// observed), the state's mean `a` and covariance `p` given the rows the
    /// expectation reads, and the parameters `prm` they were taken at.
    pub fn add(&mut self, s: &Shape, w: f64, y: &[f64], a: &[f64], p: &[f64], prm: &Params) {
        let m = s.m;
        let k = m + 1;
        self.aa[0] += w;
        self.sq += w * w;
        for j in 0..m {
            self.aa[j + 1] += w * a[j];
            self.aa[(j + 1) * k] += w * a[j];
            let row = &mut self.aa[(j + 1) * k + 1..(j + 2) * k];
            for ((v, ai), pi) in row.iter_mut().zip(a).zip(&p[j * m..(j + 1) * m]) {
                *v += w * (a[j] * ai + pi);
            }
        }
        let r = s.r;
        at_rank!(r, self.add_series(r, m, s.intercept, w, y, a, p, prm));
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn add_series(
        &mut self,
        r: usize,
        m: usize,
        intercept: bool,
        w: f64,
        y: &[f64],
        a: &[f64],
        p: &[f64],
        prm: &Params,
    ) {
        let t = tri(r);
        let f = &a[..r];
        for (i, &yi) in y.iter().enumerate() {
            if yi.is_nan() {
                continue;
            }
            let lam = &prm.lam[i * r..(i + 1) * r];
            let s2 = prm.s2[i];
            if lin::gt(s2, 0.0) {
                let (mut fit, mut quad) = (prm.mu[i], 0.0);
                for j in 0..r {
                    fit += lam[j] * f[j];
                    let row = &p[j * m..j * m + r];
                    let mut cross = 0.0;
                    for l in 0..j {
                        cross += row[l] * lam[l];
                    }
                    quad += lam[j] * (row[j] * lam[j] + 2.0 * cross);
                }
                let e = yi - fit;
                self.rss[i] += w * e * e;
                self.lev[i] += w * (quad / s2).clamp(0.0, 1.0);
            } else {
                self.lev[i] += w;
            }
            let v = self.vi[i] + w;
            let (step, g) = if intercept {
                (w / v, w * (self.vi[i] / v))
            } else {
                (0.0, w)
            };
            let dy = yi - self.ybar[i];
            self.ybar[i] += step * dy;
            self.myy[i] += g * dy * dy;
            let mean = &mut self.fbar[i * r..(i + 1) * r];
            let cross = &mut self.cyf[i * r..(i + 1) * r];
            let gram = &mut self.gff[i * t..(i + 1) * t];
            // The last factor first: a row of the Gram reads the means of the
            // factors before its own, not yet moved.
            for j in (0..r).rev() {
                let dj = f[j] - mean[j];
                cross[j] += g * dy * dj;
                for l in 0..=j {
                    gram[tri(j) + l] += g * dj * (f[l] - mean[l]) + w * p[j * m + l];
                }
                mean[j] += step * dj;
            }
            self.vi[i] = v;
            self.sqi[i] += w * w;
        }
    }

    /// The fewest residual degrees of freedom any series' variance is left,
    /// `V_i − H_i`, in the statistics' own weights.
    pub fn least_dof(&self) -> f64 {
        self.vi
            .iter()
            .zip(&self.lev)
            .fold(f64::INFINITY, |least, (v, h)| least.min(v - h))
    }

    /// The first half of the M-step, into `w`: the level `δ`, `S` about it,
    /// the factors' VAR and the rotation to `Q = I`, the VAR in the rotated
    /// factors. `false` where `S_xx` or `Q` is not definite by the pivot rule
    /// or no weight has been learned. Nothing of `self` moves.
    pub fn transition(&self, s: &Shape, w: &mut Work) -> bool {
        let (r, rp, k) = (s.r, s.rp(), s.m + 1);
        let v = self.aa[0];
        if !lin::gt(v, 0.0) {
            return false;
        }
        w.aa.clone_from(&self.aa);
        w.delta.clear();
        if s.intercept {
            w.delta.extend(self.aa[1..=r].iter().map(|x| x / v));
            shift_gram(&mut w.aa, s, &w.delta);
            // What the shift makes of the factors' own sums is 0, not the
            // rounding of a difference.
            for j in 1..=r {
                w.aa[j] = 0.0;
                w.aa[j * k] = 0.0;
            }
        } else {
            w.delta.resize(r, 0.0);
        }
        w.sxx.clear();
        for i in 0..rp {
            let at = (1 + r + i) * k + 1 + r;
            w.sxx.extend_from_slice(&w.aa[at..at + rp]);
        }
        if !lin::chol(&w.sxx, rp, &mut w.l) {
            return false;
        }
        // A = S_fx S_xx⁻¹, a row at a time: A_iᵀ = S_xx⁻¹ S_fx,iᵀ.
        let tr = &mut w.next.tr;
        tr.clear();
        for i in 0..r {
            let at = (1 + i) * k + 1 + r;
            tr.extend_from_slice(&w.aa[at..at + rp]);
            lin::chol_solve(&w.l, rp, &mut tr[i * rp..(i + 1) * rp]);
        }
        // Q = (S_ff − A S_fxᵀ) / V.
        w.q.clear();
        for i in 0..r {
            for j in 0..r {
                let at = (1 + j) * k + 1 + r;
                let fit: f64 = tr[i * rp..(i + 1) * rp]
                    .iter()
                    .zip(&w.aa[at..at + rp])
                    .map(|(a, x)| a * x)
                    .sum();
                w.q.push((w.aa[(1 + i) * k + 1 + j] - fit) / v);
            }
        }
        lin::symmetrize(&mut w.q, r);
        if !lin::chol(&w.q, r, &mut w.c) {
            return false;
        }
        w.rot.set(&w.c, r);
        // A_l in the rotated factors, C⁻¹ A_l C.
        w.rot.right_c(tr, r, rp, 0, s.p);
        w.rot.left(tr, r, rp, 0, 1);
        true
    }

    /// The second half: each series' regression and variance, the rest of
    /// `w.next`, in the factors [`Stats::transition`] left in `w`. A series
    /// with no weight or no factor of its Gram keeps `prm`'s fit, written in
    /// those factors.
    pub fn series(&self, s: &Shape, prm: &Params, w: &mut Work) {
        w.next.lam.clone_from(&prm.lam);
        w.next.mu.clone_from(&prm.mu);
        w.next.s2.clone_from(&prm.s2);
        let r = s.r;
        w.tri.resize(tri(r), 0.0);
        w.coef.resize(r, 0.0);
        at_rank!(r, self.regress(r, s.n, s.intercept, w));
    }

    #[inline(always)]
    fn regress(&self, r: usize, n: usize, intercept: bool, w: &mut Work) {
        let t = tri(r);
        let (l, coef) = (&mut w.tri[..t], &mut w.coef[..r]);
        let (delta, c) = (&w.delta[..r], &w.rot.c[..r * r]);
        for i in 0..n {
            let vi = self.vi[i];
            let cross = &self.cyf[i * r..(i + 1) * r];
            let lam = &mut w.next.lam[i * r..(i + 1) * r];
            coef.copy_from_slice(cross);
            if lin::gt(vi, 0.0) && solve_packed(r, &self.gff[i * t..(i + 1) * t], l, coef) {
                let mean = &self.fbar[i * r..(i + 1) * r];
                let (mut level, mut fit) = (0.0, 0.0);
                for j in 0..r {
                    level += coef[j] * (mean[j] - delta[j]);
                    fit += coef[j] * cross[j];
                }
                w.next.mu[i] = if intercept { self.ybar[i] - level } else { 0.0 };
                w.next.s2[i] = self.variance(i, fit, intercept);
            } else {
                coef.copy_from_slice(lam);
                if intercept {
                    for j in 0..r {
                        w.next.mu[i] += coef[j] * delta[j];
                    }
                }
            }
            // λ in the rotated factors: Cᵀ λ.
            for j in 0..r {
                let mut v = 0.0;
                for u in j..r {
                    v += coef[u] * c[u * r + j];
                }
                lam[j] = v;
            }
        }
    }

    /// `R_i`, held to `M_i` where the spread has as many degrees of freedom
    /// (the module docs, *One wild value*).
    #[inline(always)]
    fn residual(&self, i: usize, intercept: bool) -> f64 {
        if intercept && self.sqi[i] > self.lev[i] * self.vi[i] {
            self.rss[i]
        } else {
            self.rss[i].min(self.myy[i])
        }
    }

    /// `σ²_i`, for `fit = λ_iᵀ C_i`: the root of its score where the series
    /// has residual degrees of freedom, EM's step where it has none, and at
    /// least [`VARIANCE_FLOOR`] of the series' own variance.
    #[inline(always)]
    fn variance(&self, i: usize, fit: f64, intercept: bool) -> f64 {
        let (vi, dof) = (self.vi[i], self.vi[i] - self.lev[i]);
        let total = self.myy[i] / vi;
        let resid = if dof > 0.0 {
            self.residual(i, intercept) / dof
        } else {
            (self.myy[i] - fit) / vi
        };
        if total > 0.0 {
            resid.max(VARIANCE_FLOOR * total)
        } else {
            0.0
        }
    }

    /// Take the step [`Stats::transition`] made: the origin moved by `δ` and
    /// the factors rotated, in every sum, and each `R_i` held to `M_i`.
    pub fn commit(&mut self, s: &Shape, w: &mut Work) {
        for i in 0..s.n {
            self.rss[i] = self.residual(i, s.intercept);
        }
        std::mem::swap(&mut self.aa, &mut w.aa);
        self.shift_means(s, &w.delta);
        let (k, r, n) = (s.m + 1, s.r, s.n);
        w.rot.left(&mut self.aa, k, k, 1, s.p + 1);
        w.rot.right(&mut self.aa, k, k, 1, s.p + 1);
        w.rot.right(&mut self.fbar, n, r, 0, 1);
        w.rot.right(&mut self.cyf, n, r, 0, 1);
        w.rot.gram(&mut self.gff);
    }

    /// `f ← f − δ` in the means about which each series' sums are taken; the
    /// sums themselves do not see it.
    fn shift_means(&mut self, s: &Shape, delta: &[f64]) {
        for mean in self.fbar.chunks_exact_mut(s.r) {
            for (v, d) in mean.iter_mut().zip(delta) {
                *v -= d;
            }
        }
    }

    /// `f ← f − δ` in every sum, for any `δ`.
    #[cfg(test)]
    pub fn shift(&mut self, s: &Shape, delta: &[f64]) {
        shift_gram(&mut self.aa, s, delta);
        self.shift_means(s, delta);
    }
}

/// `S` for every factor and lag less `δ`: with `e = [0, δ, …, δ]` and `s`
/// the first column of `S`, `S − e sᵀ − s eᵀ + V e eᵀ`.
fn shift_gram(aa: &mut [f64], s: &Shape, delta: &[f64]) {
    let k = s.m + 1;
    let v = aa[0];
    // The block first, from the sums as they stand; then the sums.
    for i in 1..k {
        let (di, si) = (delta[(i - 1) % s.r], aa[i * k]);
        for j in 1..=i {
            let (dj, sj) = (delta[(j - 1) % s.r], aa[j * k]);
            let x = aa[i * k + j] - (di * sj + dj * si) + v * di * dj;
            aa[i * k + j] = x;
            aa[j * k + i] = x;
        }
    }
    for i in 1..k {
        let x = aa[i * k] - v * delta[(i - 1) % s.r];
        aa[i * k] = x;
        aa[i] = x;
    }
}

/// Solve `G x = b` in place for a packed lower triangle `g`, by its `L D Lᵀ`
/// factor in `l` (`D⁻¹` on the diagonal): the Cholesky factor's pivots
/// squared, held to its pivot rule. `false`, `b` untouched, where one fails.
#[inline(always)]
fn solve_packed(r: usize, g: &[f64], l: &mut [f64], b: &mut [f64]) -> bool {
    for j in 0..r {
        let jj = tri(j) + j;
        // Row j of `L D`, then of `L`, and the pivot.
        let mut d = g[jj];
        for t in 0..j {
            let mut v = g[tri(j) + t];
            for u in 0..t {
                v -= l[tri(j) + u] * l[tri(t) + u];
            }
            l[tri(j) + t] = v;
        }
        for t in 0..j {
            let v = l[tri(j) + t];
            let x = v * l[tri(t) + t];
            d -= v * x;
            l[tri(j) + t] = x;
        }
        if !lin::gt(d, lin::PIVOT_FLOOR * g[jj].abs()) || !d.is_finite() {
            return false;
        }
        l[jj] = 1.0 / d;
    }
    for i in 0..r {
        for t in 0..i {
            b[i] -= l[tri(i) + t] * b[t];
        }
    }
    for i in (0..r).rev() {
        b[i] *= l[tri(i) + i];
        for t in i + 1..r {
            b[i] -= l[tri(t) + i] * b[t];
        }
    }
    true
}

/// A change of the factors' coordinates, `f ← C⁻¹ f` for `C` lower
/// triangular, applied in place, block by block, to a matrix's rows or
/// columns.
#[derive(Debug, Clone, Default)]
pub struct Rotation {
    r: usize,
    /// `C⁻¹`, lower triangular.
    inv: Vec<f64>,
    /// `C`.
    c: Vec<f64>,
}

impl Rotation {
    /// `C`, row-major.
    #[cfg(test)]
    pub fn c(&self) -> &[f64] {
        &self.c
    }

    pub fn set(&mut self, c: &[f64], r: usize) {
        self.r = r;
        self.c.clear();
        self.c.extend_from_slice(c);
        self.inv.clear();
        self.inv.resize(r * r, 0.0);
        for j in 0..r {
            // Column j of C⁻¹: C x = e_j by forward substitution.
            for i in j..r {
                let mut v = if i == j { 1.0 } else { 0.0 };
                for l in j..i {
                    v -= c[i * r + l] * self.inv[l * r + j];
                }
                self.inv[i * r + j] = v / c[i * r + i];
            }
        }
    }

    /// `D X` for `D` the block diagonal of `blocks` copies of `C⁻¹` on rows
    /// `off..off + blocks r` of `x` (`rows x cols`).
    pub fn left(&self, x: &mut [f64], rows: usize, cols: usize, off: usize, blocks: usize) {
        let r = self.r;
        debug_assert!(off + blocks * r <= rows);
        for b in 0..blocks {
            let base = off + b * r;
            // The last row first: it reads the rows above it as they were.
            for i in (0..r).rev() {
                let (above, at) = x.split_at_mut((base + i) * cols);
                let row = &mut at[..cols];
                let d = self.inv[i * r + i];
                row.iter_mut().for_each(|v| *v *= d);
                for l in 0..i {
                    let d = self.inv[i * r + l];
                    let from = &above[(base + l) * cols..(base + l + 1) * cols];
                    for (v, u) in row.iter_mut().zip(from) {
                        *v += d * u;
                    }
                }
            }
        }
    }

    /// `X Dᵀ`: each row's segments at columns `off..` by `C⁻¹`.
    pub fn right(&self, x: &mut [f64], rows: usize, cols: usize, off: usize, blocks: usize) {
        let r = self.r;
        debug_assert_eq!(x.len(), rows * cols);
        at_rank!(r, {
            let inv = &self.inv[..r * r];
            for row in x.chunks_exact_mut(cols) {
                for seg in row[off..off + blocks * r].chunks_exact_mut(r) {
                    for i in (0..r).rev() {
                        let mut v = 0.0;
                        for l in 0..=i {
                            v += inv[i * r + l] * seg[l];
                        }
                        seg[i] = v;
                    }
                }
            }
        });
    }

    /// `X D⁻¹`: each row's segments at columns `off..` by `Cᵀ`.
    pub fn right_c(&self, x: &mut [f64], rows: usize, cols: usize, off: usize, blocks: usize) {
        let r = self.r;
        debug_assert_eq!(x.len(), rows * cols);
        for row in x.chunks_exact_mut(cols) {
            for seg in row[off..off + blocks * r].chunks_exact_mut(r) {
                for i in 0..r {
                    seg[i] = (i..r).map(|l| self.c[l * r + i] * seg[l]).sum();
                }
            }
        }
    }

    /// `C⁻¹ G C⁻ᵀ` of each packed lower triangle in `g`.
    pub fn gram(&self, g: &mut [f64]) {
        let r = self.r;
        at_rank!(r, {
            let inv = &self.inv[..r * r];
            for g in g.chunks_exact_mut(tri(r)) {
                rotate_packed(r, inv, g);
            }
        });
    }
}

/// `D G Dᵀ` in place for a packed lower triangle and `D` lower triangular.
#[inline(always)]
fn rotate_packed(r: usize, d: &[f64], g: &mut [f64]) {
    // G ← D G Dᵀ one elementary step at a time: row and column `i` become
    // `Σ_l≤i D_il` of rows and columns `l`, the last first, so the rows
    // above are as they were.
    for i in (0..r).rev() {
        let dii = d[i * r + i];
        // The new diagonal, from the old entries.
        let mut diag = 0.0;
        for l in 0..=i {
            let mut v = 0.0;
            for u in 0..=i {
                let at = if u <= l { tri(l) + u } else { tri(u) + l };
                v += d[i * r + u] * g[at];
            }
            diag += d[i * r + l] * v;
        }
        // Against the factors before it, then those after, already rotated
        // on their own side.
        for j in 0..i {
            let mut v = dii * g[tri(i) + j];
            for l in 0..i {
                let at = if j <= l { tri(l) + j } else { tri(j) + l };
                v += d[i * r + l] * g[at];
            }
            g[tri(i) + j] = v;
        }
        for k in i + 1..r {
            let mut v = dii * g[tri(k) + i];
            for l in 0..i {
                v += d[i * r + l] * g[tri(k) + l];
            }
            g[tri(k) + i] = v;
        }
        g[tri(i) + i] = diag;
    }
}

#[cfg(test)]
thread_local! {
    /// The steps [`Stats::step_decay`] has solved for the decay that leaves
    /// the floor, rather than taking the step's own at once.
    static ROOTS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod av_tests;

#[cfg(test)]
mod step_decay_tests;
