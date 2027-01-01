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
//! It is the default's alone ([`Robust::set_ridge_by_curvature`]): a ridge the
//! caller sets, and `standardize`, keep the scales over every row at its
//! weight, as does a state saved before schema 78.

use super::quantile_refit::{majorizer_row_scaled, psi, stream_row_scaled};
use super::{Drawn, Robust, RowUpdate};
use crate::huber_refit::Rows;
use crate::solve::{QuadWork, SpdFactor};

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

    /// Target `j`'s features' scales rebuilt from a refit's rows, row `i` at
    /// `weight(i)`, its decay to now included. Nothing without the
    /// curvature's scales: a refit leaves every row its weight.
    pub(super) fn rescale(&mut self, j: usize, rows: &Rows<'_>, weight: impl Fn(usize) -> f64) {
        if !self.ridge_by_curvature {
            return;
        }
        let mut d = crate::EwDiag::new(self.cfg.n_features);
        for i in 0..rows.len() {
            let w = weight(i);
            d.update(
                rows.x(i),
                1.0,
                if w > 0.0 && w.is_finite() { w } else { 0.0 },
            );
        }
        self.spread[j] = d;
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
    /// Where the band holds no row a coefficient (`sparse`), every row is the
    /// majorizer's, at its weight. Otherwise a row outside the band is put to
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
        if sparse {
            self.replay_rows(j, rows, z, |i| {
                majorizer_row_scaled(rows, r, i, h, width, tau)
            });
        } else {
            self.replay_rows(j, rows, z, |i| stream_row_scaled(rows, r, i, h, width, tau));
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
