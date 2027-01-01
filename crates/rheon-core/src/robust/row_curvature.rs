//! The features' scales under the default ridge, counted in the curvature each
//! row brings the fit, and what follows from them (the module docs of
//! [`super`]; docs/PLAN.md tasks 1088 and 1089).
//!
//! **The fault.** The default ridge holds each slope back by `λ` times its
//! feature's variance, and the variance was taken over every row at the row's
//! weight `w`. A row whose residual is large brings the fit far less than `w`:
//! a `huber` row past the cut is taken at `w·cut/|r|`, and a `quantile` row
//! outside the band brings its score and no curvature at all. So one row with a
//! feature at `1e6`, in a stream whose features are of size 1, raised that
//! feature's variance to `1e12/n` where the Gram held `1`, the ridge came to
//! `1e-6 · 1e12/n` of the Gram, and the slope went to 0 for as long as the row
//! was remembered: for good without a half-life.
//!
//! **The curvature of a row.** With `s` the residual scale, `h = s·width` the
//! band's half-width, `τ` the level the smoothed loss is run at and `ψ(r) = τ`
//! above the fit and `τ − 1` below it, the smoothed score is 0 at the residual
//! `t₀ = −2h(τ − ½)`, and the row's secant curvature is the slope of the line
//! from there to its own score:
//!
//! ```text
//! c(r) = w / (2·width)               |r| < h
//!        w·s·ψ(r) / (r − t₀)         otherwise
//! ```
//!
//! A row inside the band is the least-squares row of target `y − t₀` at weight
//! `c(r)`; a row outside it is the same row with its curvature left out of the
//! Gram, a nudge of `c(r)·(r − t₀) = w·s·ψ(r)`. `|t₀| < h ≤ |r|` there, so
//! `c(r)` is positive. For `huber` the secant through 0 is the weight the row
//! has in the Gram already.
//!
//! **What takes it.**
//!
//! 1. *The features' scales* ([`Robust::scale_weight`]): each learned row at
//!    `c(r)` in place of `w`. The ridge is then `λ` of a variance the rows'
//!    own curvature weighs, and no row can raise it that the fit does not hold.
//! 2. *The entry* ([`Secant::passes`]). A step `c(r)(r − t₀)/W` of a row whose
//!    full leverage is `m = z'M⁻¹z` (`W` the band's weight, `M` its system)
//!    moves the row's own fit by `c(r)·m/W · (r − t₀)`, which is past the place
//!    where its score is 0 exactly where `c(r)·m/W > 1`: the curvature left
//!    out is then more than the curvature there, and the row enters the Gram
//!    with it. Otherwise a feature whose far rows are all outside the band has
//!    a scale its Gram does not hold, and the ridge outweighs it again.
//! 3. *The solve* ([`crate::solve::SpdFactor::solve_refined`]): `β = β₁ + λA⁻¹β₁`, with `β₁`
//!    the ridge's own solution. The fit's shrinkage falls from `λA⁻¹` to its
//!    square, so what scale is still too large costs a slope `ρ²` of itself
//!    and not `ρ`, `ρ` the ridge over the curvature in the Gram; a direction
//!    the rows do not determine at all still goes to 0.
//! 4. *The refits*: their scales are rebuilt from the weights they leave the
//!    rows at ([`Robust::rescale`]), and `quantile`'s sums hold the rows that
//!    pass the entry and solve to the fit its passes came to
//!    ([`Robust::rebuild_sums`]).
//! 5. *`huber`'s MAD* ([`crate::EwQuantile::hold_the_heavier`]). A target that
//!    repeats one value on most rows holds the fit to it, and the other rows'
//!    weight `w·δs/|r|` falls with the scale `s` to nothing. A feature that
//!    is constant over the rows on the value has then only their curvature in
//!    its scale, so the ridge no longer takes its slope to 0 exactly, and the
//!    rows on the value leave residuals of `1e-287` where they left 0. The
//!    sketch's band reached up from the lowest residual above 0, so once the
//!    fit moved off the value the scale read `1e-294` and took thousands of
//!    rows to climb back, and no row had weight while it did. The band is
//!    placed by weight instead, while the median is 0.
//!
//! 6. *What is no residual* ([`Robust::take_resolution`]). A target that
//!    repeats one value on most rows, or lies on one line of its features, has
//!    that line for its fit, and the residuals of the rows on it are the
//!    solve's own error: what the ridge still holds back, and rounding. The
//!    refined solve leaves `1e-13` there where the plain one left `1e-7`. The
//!    sketch that `quantile`'s level is read from spans a few thousand times
//!    the size it is placed at, so placed by such residuals it held none of the
//!    target's own: a fit at a tail level stood on the line for good, and the
//!    level served on top read 0. So a residual within the fit's resolution is
//!    0, and a row that leaves one is in the band however narrow.
//! 7. *The scale where there is none to read* ([`Robust::residual_scale`]). A
//!    MAD within the resolution says nothing of the target. `huber` then has no
//!    scale, as at a MAD of 0, and its rows are least-squares rows. Those would
//!    move a `quantile` fit off a line its level lies on, towards the mean, so
//!    its scale is read from its level ([`Robust::scale_past_resolution`]): a
//!    fit at its level, to its resolution, is given one of no size beside it,
//!    and stays; any other the one at which the band reaches the level.
//! 8. *A band that holds no rows* ([`Robust::scale_of_starved`]). The MAD is
//!    about the median, so it says nothing of how far off the rows the fit is.
//!    A fit `1e-9` off the line whose residuals spread by `1e-10` has a band
//!    that holds no row of the line; its weight decayed until the next rows
//!    were least-squares rows, and one far row was then the fit. So where the
//!    band holds fewer rows than it is drawn to hold, and the level is outside
//!    it but no further off than the root mean square of the residuals, it is
//!    drawn to reach the level. Further off, every row has moved at once, as
//!    when the target jumps: the rows that follow are then least-squares rows,
//!    which go after it in a few, where a band drawn so wide would take tens.
//!
//! It is the default's alone ([`Robust::set_ridge_by_curvature`]): a ridge the
//! caller sets, and `standardize`, keep the scales over every row at its
//! weight, as does a state saved before schema 78.

use super::quantile_refit::{majorizer_row_scaled, psi, stream_row_scaled};
use super::{
    Drawn, HuberScale, NORMAL_Q3, Robust, RobustLoss, RowUpdate, SolveScratch, SolvedSystem, col_of,
};
use crate::huber_refit::Rows;
use crate::solve::{QuadWork, SpdFactor};
use crate::stats::LevelSketch;

/// A row outside the band as the least-squares row it stands for (the module
/// docs).
#[derive(Debug, Clone, Copy)]
pub(super) struct Secant {
    /// `c(r)`.
    pub(super) weight: f64,
    /// `y − t₀`, where its score is 0.
    pub(super) target: f64,
}

impl Secant {
    /// Of a row with target `y` and residual `r` outside the band of
    /// half-width `h`, whose nudge is `w·s·ψ(r)`.
    pub(super) fn of(nudge: f64, (y, r): (f64, f64), h: f64, tau: f64) -> Self {
        let t0 = -2.0 * h * (tau - 0.5);
        Self {
            weight: nudge / (r - t0),
            target: y - t0,
        }
    }

    /// Whether the row's own step, against a band of weight `aged` that it
    /// moves by `movement` a unit, would pass its target: `c·z'M⁻¹z > 1`.
    pub(super) fn passes(&self, movement: f64, aged: f64) -> bool {
        self.weight / aged * movement > 1.0
    }

    /// The row, entered with its curvature.
    pub(super) fn row(&self) -> RowUpdate {
        RowUpdate::Fit {
            w: self.weight,
            target: self.target,
        }
    }
}

impl Robust {
    /// Whether the features' scales count each row at its curvature (the
    /// module docs).
    #[inline]
    pub fn ridge_by_curvature(&self) -> bool {
        self.ridge_by_curvature
    }

    /// Turn the curvature's scales on, and the relative ridge they are for
    /// ([`Self::set_ridge_relative`]), or both off: configuration that travels
    /// with the saved state (absent, `false`, in one saved before schema 78,
    /// which goes on as it was, to the bit).
    pub fn set_ridge_by_curvature(&mut self, on: bool) -> Result<(), String> {
        self.set_ridge_relative(on)?;
        self.ridge_by_curvature = on;
        self.mad.iter_mut().for_each(|q| q.hold_the_heavier(on));
        Ok(())
    }

    /// The weight a learned row has in its features' scales: `curvature`, the
    /// row's own, or without the curvature's scales the row's `weight`. A row
    /// that brings the fit nothing -- no weight, one a redescending norm
    /// rejects, a residual that overflowed -- has none.
    #[inline]
    pub(super) fn scale_weight(&self, weight: f64, curvature: f64) -> f64 {
        if !self.ridge_by_curvature {
            weight
        } else if weight > 0.0 && curvature > 0.0 && curvature.is_finite() {
            curvature
        } else {
            0.0
        }
    }

    /// The solution of a system factorized as `f`, with `raise` added to its
    /// diagonal to factorize at all: refined (the module docs, 3) under the
    /// curvature's scales. A raised system is solved as it stands, since it has
    /// no digits below the raise to give back.
    pub(super) fn solution<'w>(
        &self,
        f: &SpdFactor,
        raise: f64,
        (work, first): (&'w mut QuadWork, &mut Vec<f64>),
        rhs: impl FnMut(usize) -> f64,
    ) -> &'w [f64] {
        if self.ridge_by_curvature && raise == 0.0 {
            f.solve_refined(work, first, self.cfg.ridge, rhs)
        } else {
            f.solve_one(work, rhs)
        }
    }

    /// The residual `e` of target `j`, 0 where it is within the fit's own
    /// resolution (the module docs, 6).
    #[inline]
    pub(super) fn resolved(&self, j: usize, e: f64) -> f64 {
        match self.resolution.get(j) {
            Some(&least) if e.abs() <= least => 0.0,
            _ => e,
        }
    }

    /// The size under which a residual of target `j` is the solve's own
    /// ([`Self::resolved`]), 0 for none.
    #[inline]
    pub(super) fn least_residual(&self, j: usize) -> f64 {
        self.resolution.get(j).copied().unwrap_or(0.0)
    }

    /// Target `j`'s residual scale: `s` as it is read, where the residual it is
    /// read from is past the fit's own resolution. Otherwise `off` says how far
    /// the fit is from its level and the scale at which the band reaches there
    /// (the module docs, 7). Within the resolution the fit is at its level, and
    /// the scale is one of no size beside it: the rows on the line are in the
    /// band as they are, and the steps of the others, in units of the scale,
    /// move nothing. None under a loss that has no level.
    #[inline]
    pub(super) fn scale_past_resolution(
        &self,
        j: usize,
        s: Option<f64>,
        off: impl FnOnce() -> Option<(f64, Option<f64>)>,
    ) -> Option<f64> {
        let (least, per) = (self.least_residual(j), self.residual_per_scale());
        if least == 0.0 || s.is_some_and(|s| s * per > least) {
            return s;
        }
        let (off, at) = off()?;
        if off.abs() > least {
            at
        } else {
            Some(f64::EPSILON * least)
        }
    }

    /// The scale `s` of target `j`, and where the band it draws holds fewer
    /// rows than a band is drawn to hold ([`super::quantile_band::QuantileBand::need`]) and the
    /// fit's level lies outside it, within the root mean square of the residuals,
    /// the scale at which the band reaches the level ([`Self::scale_to_level`]). `s` is the residuals' spread about
    /// their median and holds nothing of how far off them the fit is: a fit
    /// that misses a repeated value by more than `s` has a band that holds none
    /// of the rows at it. A level past the root mean square is the whole target's
    /// move, which the least-squares rows follow sooner.
    pub(super) fn scale_of_starved(&self, j: usize, s: Option<f64>) -> Option<f64> {
        let (RobustLoss::Quantile { tau }, true, Some(scale)) =
            (self.cfg.loss, self.ridge_by_curvature, s)
        else {
            return s;
        };
        let (present, kish) = (self.wobs[j], self.counts(j, 1.0).1);
        let held = self.wband.get(j).copied().unwrap_or(self.wj[j]);
        if !self.reads_level(j) || held * kish >= self.band(tau).need() * present {
            return s;
        }
        match (self.scale_to_level(j), self.drawn(j, tau, kish)) {
            (Some((off, Some(at))), Some(d))
                if off.abs() > scale * d.width && off * off < self.sig2[j] =>
            {
                Some(at)
            }
            _ => s,
        }
    }

    /// How far target `j`'s fit is from its level ([`Self::level`]), and the
    /// scale at which the band reaches there, to what the store's buckets
    /// know of it. `None` under a loss without a level.
    pub(super) fn scale_to_level(&self, j: usize) -> Option<(f64, Option<f64>)> {
        let RobustLoss::Quantile { tau } = self.cfg.loss else {
            return None;
        };
        if !self.reads_level(j) {
            return None;
        }
        let off = self.level(j);
        let drawn = self.drawn(j, tau, self.counts(j, 1.0).1);
        let reach = off.abs() * (1.0 + LevelSketch::TWO_BUCKETS);
        Some((off, drawn.map(|d| reach / d.width)))
    }

    /// The residual a scale of 1 is read from: the MAD over `Φ⁻¹(3/4)`, or the
    /// root mean square itself.
    fn residual_per_scale(&self) -> f64 {
        match self.cfg.huber_scale {
            HuberScale::Mad => NORMAL_Q3,
            HuberScale::Rms => 1.0,
        }
    }

    /// Read target `j`'s resolution from the solve that gave `beta`, whose
    /// factor is `sys`'s, with its first solution in `sc`: the size a residual
    /// of a row on the fit's own line has from the solve alone, for a row whose
    /// features stand one scale from their means. With `β̃₁` the ridge's own
    /// solution in the units the system is solved in, `d = β̃ − β̃₁ = λA⁻¹β̃₁` the
    /// refinement's step, `u` half a unit in the last place and `k` slopes,
    ///
    /// ```text
    /// ‖λA⁻¹d‖₁                                what the ridge still holds back
    /// + (3k + 1) u ‖A⁻¹β̃₁‖₁                   the solve's rounding, d/λ
    /// + (2k + 2) u (|ȳ| + Σ|βᵢ|(sᵢ + 2|mᵢ|))   the rounding of ȳ − m'β + x'β
    /// ```
    ///
    /// The first is the refined solution's shrinkage `(λA⁻¹)²` of the solution
    /// without a ridge, to its leading term. The second is the backward error
    /// of a Cholesky solve of order `k` (Higham, *Accuracy and Stability of
    /// Numerical Algorithms*, theorem 10.4) carried through `A⁻¹`, `A`'s
    /// diagonal being about 1. The third counts the operations: one for the
    /// stored mean, `k` products and differences for the intercept, `k + 1`
    /// for the prediction.
    ///
    /// `λA⁻¹` shortens a vector, so the first is at most `√k‖d‖₂`. A scale past
    /// that and the rounding needs no more said, and the resolution is 0
    /// (`lazy`, the stream's solves): the third solve is made only where the
    /// scale is that small, or there is none. A refit's passes read their own
    /// residuals, so they always make it.
    ///
    /// It is the solve's own error only where the ridge has no part in the fit.
    /// A plain solve leaves the share `λ` of a slope out where the rows hold
    /// the feature's whole variance. The refined one leaves `q²` out, `q =
    /// ‖λA⁻¹d‖₁/‖d‖₁` the share of its step that is still left. Where that is
    /// more than `λ` the Gram holds little of the feature the scale is of, as
    /// where the scale is a few far rows', the ridge shapes the fit, and what
    /// it holds back is in the residuals of ordinary rows: none is read.
    /// Nor of a raised system, solved without the refinement.
    pub(super) fn take_resolution(
        &mut self,
        sc: &mut SolveScratch,
        j: usize,
        (sys, beta): (Option<&SolvedSystem>, &[f64]),
        lazy: bool,
    ) {
        if !self.ridge_by_curvature {
            return;
        }
        let read = self.solve_resolution(sc, j, (sys, beta), lazy);
        self.resolution.resize(self.cfg.n_targets, 0.0);
        self.resolution[j] = if read.is_finite() { read } else { 0.0 };
    }

    fn solve_resolution(
        &self,
        sc: &mut SolveScratch,
        j: usize,
        (sys, beta): (Option<&SolvedSystem>, &[f64]),
        lazy: bool,
    ) -> f64 {
        let u = 0.5 * f64::EPSILON;
        let level = self.ybar[j].abs();
        let Some(sys) = sys else {
            return 2.0 * u * level;
        };
        if !sys.raised.is_empty() {
            return 0.0;
        }
        let off = usize::from(self.cfg.fit_intercept);
        let (kept, ridge, cov) = (sc.keep.len(), self.cfg.ridge, &self.cov[j]);
        let (mut terms, mut d1, mut d2) = (level, 0.0, 0.0);
        for (first, &i) in sc.first.iter_mut().zip(&sc.keep) {
            let (b, s) = (beta[i + off], sc.s[i]);
            terms += b.abs() * (s + 2.0 * cov.mean(i + off).abs());
            // The refinement's step, in place of the first solution.
            *first = b * s - *first;
            d1 += first.abs();
            d2 += *first * *first;
        }
        let k = kept as f64;
        let rounding = u * ((3.0 * k + 1.0) * d1 / ridge + (2.0 * k + 2.0) * terms);
        let most = (k * d2).sqrt() + rounding;
        if lazy
            && self
                .scale_read(j)
                .is_some_and(|s| s * self.residual_per_scale() > most)
        {
            return 0.0;
        }
        let (work, d) = (col_of(&mut sc.cols, kept), &sc.first);
        let held = sys.factor.solve_one(work, |i| ridge * d[i]);
        let held = held.iter().map(|v| v.abs()).sum::<f64>();
        // `q² > λ`, `q` the share of its step each refinement leaves.
        if held * held > ridge * d1 * d1 {
            return 0.0;
        }
        held + rounding
    }

    /// Target `j`'s features' scales rebuilt from a refit's rows, row `i` at
    /// `weight(i)`, its decay to now included. Nothing without the
    /// curvature's scales: a refit leaves every row its weight.
    pub(super) fn rescale(&mut self, j: usize, rows: &Rows<'_>, weight: impl Fn(usize) -> f64) {
        if !self.ridge_by_curvature {
            return;
        }
        let d = &mut self.spread[j];
        d.clear();
        for i in 0..rows.len() {
            let w = weight(i);
            d.update(
                rows.x(i),
                1.0,
                if w > 0.0 && w.is_finite() { w } else { 0.0 },
            );
        }
        self.mark_spread_scale_dirty(j);
        self.flush_spread_scale_target(j);
    }

    /// Row `i`'s curvature against a refit's fit, whose residuals are `r`, in
    /// the band of half-width `h`, at its decayed weight `v`.
    pub(super) fn refit_curvature(v: f64, r: f64, h: f64, (width, tau): (f64, f64)) -> f64 {
        if r.abs() < h {
            v / (2.0 * width)
        } else {
            Secant::of(v * (h / width) * psi(r, tau), (0.0, r), h, tau).weight
        }
    }

    /// Target `j`'s sums rebuilt at the fit `b` a quantile refit's passes came
    /// to, whose residuals are `r`, in the band `(h, width, tau)`: each row as
    /// the stream takes it, scored by that fit.
    ///
    /// Where the band holds no row a coefficient (`sparse`), or holds a feature
    /// still that the rows move, every row is the majorizer's, at its weight, as
    /// in the passes. Otherwise a row outside the band is put to
    /// the stream's own entry (the module docs, 2) against the band's rebuilt
    /// system, every row against the same one, and the rows that pass it are
    /// in the Gram at their curvature; so is one whose leverage is unbounded, a
    /// feature that no row of the band moves. The band's weight counts its own
    /// rows alone.
    ///
    /// The sums then solve to `b`: `C b` for the centred cross-moments and the
    /// fit at the means for the target's (`R b − m ȳ` through the origin).
    /// Left at the rows' own, they solve to one more full step from `b`. That is
    /// none where the passes converged. Where they stopped short, as on a
    /// target with a repeated value the band has closed on, the loss still
    /// slopes along a direction that no row of the band moves, and a wild row
    /// may be all the curvature the rebuilt Gram has there: the step is that
    /// slope over next to nothing, and it served predictions of 1,000 for
    /// targets of size 1.
    pub(super) fn rebuild_sums(
        &mut self,
        j: usize,
        (rows, v): (&Rows<'_>, &[f64]),
        (b, r): (&[f64], &[f64]),
        (h, width, tau): (f64, f64, f64),
        (sparse, z): (bool, &mut [f64]),
    ) {
        let mut sparse = sparse;
        if !sparse {
            self.replay_rows(j, rows, z, |i| stream_row_scaled(rows, r, i, h, width, tau));
            sparse = self.ridge_by_curvature && self.band_misses_active_feature(j);
        }
        if sparse {
            self.replay_rows(j, rows, z, |i| {
                majorizer_row_scaled(rows, r, i, h, width, tau)
            });
        }
        if !self.ridge_by_curvature {
            return;
        }
        let curvature = |i: usize| Self::refit_curvature(v[i], r[i], h, (width, tau));
        self.rescale(j, rows, curvature);
        *self.systems.slot(self.cfg.n_targets, j) = None;
        let aged = self.wj[j];
        if !sparse && aged > 0.0 {
            let row = std::mem::take(&mut self.zbuf);
            self.zbuf.resize(z.len(), 1.0);
            let off = usize::from(self.cfg.fit_intercept);
            let enters: Vec<bool> = (0..rows.len())
                .map(|i| {
                    if r[i].abs() < h {
                        return false;
                    }
                    self.zbuf[off..].copy_from_slice(rows.x(i));
                    let weight = curvature(i);
                    weight > 0.0 && {
                        let m = self.nudge_movement(j);
                        m == f64::INFINITY
                            || Secant {
                                weight,
                                target: 0.0,
                            }
                            .passes(m, aged)
                    }
                })
                .collect();
            self.zbuf = row;
            if enters.contains(&true) {
                let band = self.wband[j];
                self.replay_rows(j, rows, z, |i| {
                    let taken = stream_row_scaled(rows, r, i, h, width, tau);
                    match taken {
                        RowUpdate::Nudge { nudge } if enters[i] => {
                            Secant::of(nudge, (rows.y(i), r[i]), h, tau).row()
                        }
                        _ => taken,
                    }
                });
                self.wband[j] = band;
            }
        }
        self.sums_solve_to(j, b);
    }

    /// Target `j`'s sums set to solve to `b` without the ridge
    /// ([`Self::rebuild_sums`]).
    fn sums_solve_to(&mut self, j: usize, b: &[f64]) {
        let (cov, k) = (&self.cov[j], self.cfg.k_total());
        let cross = self.cross[j].iter_mut().enumerate().take(k);
        if self.cfg.fit_intercept {
            self.ybar[j] = b[0] + (1..k).map(|l| cov.mean(l) * b[l]).sum::<f64>();
            // The intercept's own place holds 0.
            for (i, c) in cross {
                let of = |l: usize| cov.cov(i, l) * b[l];
                *c = if i == 0 { 0.0 } else { (1..k).map(of).sum() };
            }
        } else {
            let y = self.ybar[j];
            for (i, c) in cross {
                let fit: f64 = (0..k).map(|l| cov.raw(i, l) * b[l]).sum();
                *c = fit - cov.mean(i) * y;
            }
        }
        self.ybar_lo[j] = 0.0;
    }

    /// The row in `zbuf`, outside target `j`'s band, as the least-squares row
    /// it enters the Gram as (the module docs, 2), or `None` where its step
    /// stays short of its target, or where it has no leverage to read.
    pub(super) fn enters_by_step(
        &self,
        (nudge, movement, aged): (f64, f64, f64),
        (y, r): (f64, f64),
        (band, scale): (Option<Drawn>, Option<f64>),
    ) -> Option<Secant> {
        if !self.ridge_by_curvature || !movement.is_finite() {
            return None;
        }
        let (Drawn { width, tau }, s) = (band?, scale?);
        let secant = Secant::of(nudge, (y, r), s * width, tau);
        secant.passes(movement, aged).then_some(secant)
    }

    /// Whether the flag fits the model it was saved with.
    pub(super) fn validate_ridge_by_curvature(&self) -> Result<(), String> {
        if self.ridge_by_curvature && !self.ridge_relative {
            return Err(format!(
                "{}: it is damaged, since its features' scales count each row at its curvature \
                 without a ridge relative to them. Load an undamaged copy of the state file, or \
                 rebuild it from its input.",
                self.cfg.kind()
            ));
        }
        let sized = self.resolution.is_empty() || self.resolution.len() == self.cfg.n_targets;
        let size = |r: &f64| r.is_finite() && *r >= 0.0;
        if !sized || !self.resolution.iter().all(size) {
            return Err(format!(
                "{}: it is damaged, since the sizes its fits resolve a residual to are not one \
                 finite number of 0 or more a target. Load an undamaged copy of the state file, \
                 or rebuild it from its input.",
                self.cfg.kind()
            ));
        }
        if self
            .mad
            .iter()
            .any(|q| q.holds_the_heavier() != self.ridge_by_curvature)
        {
            return Err(format!(
                "{}: it is damaged, since its residual scale keeps its band by another rule than \
                 its features' scales were saved with. Load an undamaged copy of the state file, \
                 or rebuild it from its input.",
                self.cfg.kind()
            ));
        }
        Ok(())
    }
}
