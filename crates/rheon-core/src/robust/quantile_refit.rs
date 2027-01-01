//! `quantile`'s refit of each target's first rows (docs/PLAN.md task 278,
//! D-Q2; [`RobustCfg::refit_rows`]), beside `huber`'s
//! ([`crate::huber_refit`]).
//!
//! **Why.** One pass takes each row as the fit before it sees it: as a
//! least-squares row while there is no band to draw, and after that as a row
//! inside the band, a least-squares row in the sums, or outside
//! it, a nudge of the score alone. Without decay a row stays in the sums
//! as it was taken, at full weight, for good. So rows the first fits took
//! as least squares, or held inside a band drawn around a pulled fit --
//! wild targets in the first rows -- keep pulling, where the batch fit of
//! every row reads them as outliers, bounded by the band's width; they
//! leave only by dilution, as `1/n`. Measured over 50 seeds without decay,
//! three targets 1e4 off in the first rows left the fit 0.22 off
//! statsmodels' `QuantReg` on the same rows at 8,000 rows.
//!
//! **What.** On the row a target's learned rows reach the count, after the
//! row's own prediction and update, its buffered rows are refit to the
//! minimum of the smoothed check loss at the band the stream would draw:
//!
//! ```text
//! v_i  = w_i · Π_{l > i} λ_l                 the row's weight, decayed to now
//! r_i  = y_i − z_i'β                         against the pass's fit
//! s    = wmedian(|r|; v) / Φ⁻¹(3/4)          the MAD, as the stream's scale
//! h    = s · width(n),  τ' = τ'(width(n))    n = (Σ v)²/Σ v², Kish's size
//! F(β) = Σ v_i ρ_h(y_i − z_i'β) + ½ · (W_h λ / 2h) · |Dβ|²
//! ρ_h(r) = r²/4h + (τ' − ½) r + h/4   (|r| < h),   ρ_τ'(r) elsewhere
//! ```
//!
//! `width` and `τ'` are the stream's own (`quantile_band`), and
//! `ρ_h` is the check loss at `τ'` convolved with a uniform kernel of half-width
//! `h`, the loss whose Newton step each row of the stream takes, and the
//! penalty is the one the model's solve puts on the band system (`W_h` the
//! band's weight, `D` the scales under `standardize`). Under the curvature's
//! scales ([`super::row_curvature`]) the solve is refined against its ridge,
//! and its step is one on the loss alone: `F` has no penalty then. A pass is that
//! Newton step, solved by the model's own solve on the sums the rows
//! rebuild at the pass's fit (`replay_rows`): a row inside the band a
//! least-squares row at target `y + 2h(τ' − ½)`, a row outside a nudge
//! `w · 2h · ψ(r)`, unbounded. A full step can overshoot -- the band's rows
//! are a curvature measured at the pass's fit, not at the next -- so the
//! step is halved until `F` at the pass's `h` does not rise, which a
//! Newton direction of a convex `F` always allows. A band of fewer than
//! one row a coefficient has no curvature to step on; such a pass takes the
//! majorizer's step instead, every row a least-squares row at weight `v_i`
//! and target `z_i'β + 2h·ρ_h'(r_i)` (`ρ_h` has curvature at most `1/2h`),
//! which moves every prediction toward its row by up to the band's width.
//! The passes run until the full step moves no buffered row's fitted value
//! by more than [`crate::huber_refit::REFIT_TOL`] of the pass's scale `s`,
//! or by a move inside the fitted values' rounding that is not under half
//! the last pass's, rounding and no longer convergence
//! (`Robust::refit_done`), or until no step along it lowers `F`
//! past `F`'s rounding (`Robust::damped`), or [`REFIT_PASSES`]; one that
//! takes them all is counted in the model's `solve_failures`, as `huber`'s
//! refit is.
//!
//! Then the target's sums are rebuilt at the converged fit -- each row as
//! the stream takes it, scored by that fit at its band, or, where the band
//! holds fewer than one row a coefficient, as the majorizer's step takes it,
//! every row at its weight, so the sums keep a weight and solve to that fit
//! -- and the scale from its residuals, and the stream goes on online. The
//! curvature's scales are rebuilt with them, the rows whose step would pass
//! their target enter the band's sums as they would on the stream, and the
//! sums are set to solve to the fit (`Robust::rebuild_sums`). A buffer the stream
//! still learns as least squares, its rows too few by Kish's size for a band
//! to be drawn, is left as the stream built it.

use super::{Drawn, HuberScale, Robust, RowUpdate, WARM_ROWS, quantile_width};
use crate::huber_refit::{
    REFIT_PASSES, REFIT_ROUNDING, REFIT_TOL, Rows, converged, fitted, kish_of_weights,
    kish_of_weights_where, pass_move, rebuild_quantile_scale, scale_of_quantile_into,
};

/// Consecutive non-contracting reversals (`dh * prev_dh < 0` with `|dh| >=
/// 0.99 * |prev_dh|`) in the recomputed band half-width `h` before the refit
/// freezes `h` and minimizes the fixed-band convex loss `F_h`. Discrete
/// order-statistic swaps in `wmedian(|r|)` can put the coupled `(β, h)`
/// iteration into a 2-cycle where each pass strictly lowers its own `F_{h_p}`
/// without settling, while converging damped oscillations shrink `|dh|` and
/// reset the counter.
const H_FREEZE_CYCLE_REVERSALS: u32 = 8;

/// Pass index at which a still-moving band half-width `h` is frozen so the
/// remaining half of [`REFIT_PASSES`] solves the strictly convex fixed-`h`
/// problem cleanly.
const H_FREEZE_PASS: usize = REFIT_PASSES / 2;

/// Consecutive sparse-band (`inside < k`) passes using the unit-weight
/// majorizer before switching to Levenberg-Marquardt blended Newton. Streams
/// that only step into the band on a handful of passes stay bit-identical to
/// the unit-weight majorizer, while sparse tail bands that would crawl past
/// 200 passes accelerate cleanly well before the cap.
const MAJORIZE_ACCEL_RUN: u32 = 16;

/// Minimum Levenberg-Marquardt outside-row weight `alpha` during accelerated
/// sparse-band (`inside < k`) passes.
const BLEND_ALPHA_MIN: f64 = 1e-6;

/// Minimum single-pass scale ratio `s / prev_s` required to read `s <=
/// REFIT_TOL * s0` as geometric scale collapse onto a point-mass face rather
/// than a single-step drop away from large initial outliers.
const SCALE_COLLAPSE_RATIO: f64 = 0.01;

/// What a pass of the refit does to the buffered rows.
#[derive(Debug, Clone, Copy)]
enum Pass {
    /// No fit yet, or no scale to draw a band in: every row least squares,
    /// as the stream takes it then.
    LeastSquares,
    /// The Newton step at the band of half-width `h`.
    Newton(f64),
    /// The majorizer's step at `h`, where the band holds fewer rows than
    /// coefficients.
    Majorize(f64),
}

#[cfg(test)]
thread_local! {
    /// The passes of each kind the refits on this thread took -- least
    /// squares, Newton, the majorizer's -- and the Newton steps halved: what
    /// a test reads to see a branch run.
    pub(super) static PASS_KINDS: std::cell::Cell<[u32; 4]> = const { std::cell::Cell::new([0; 4]) };
    /// The kind of the first pass since a test cleared it.
    pub(super) static FIRST_KIND: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Test-only switch forcing the pass loop to run to [`REFIT_PASSES`] so
    /// the `ran_to_cap() -> solve_failures += 1` contract stays covered even
    /// when every ordinary stream converges before the cap.
    pub(super) static FORCE_CAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// One pass of a refit as the tests read it ([`TRACE`]).
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PassTrace {
    /// The residual scale the pass drew its band from: none once frozen.
    pub(super) s: Option<f64>,
    /// The band's half-width.
    pub(super) h: Option<f64>,
    /// Whether the band is frozen once the pass has chosen it.
    pub(super) frozen: bool,
    /// The pass's kind ([`PASS_KINDS`]).
    pub(super) kind: usize,
    /// Whether the pass is a majorizer's accelerated by the blend, and
    /// whether it built the blended rows.
    pub(super) accel: bool,
    pub(super) blended: bool,
    /// The outside rows' weight factor in a blended pass.
    pub(super) alpha: f64,
    /// Whether the pass's move was within the stop.
    pub(super) done: bool,
    /// The damped step: none if not taken, else whether it was halved.
    pub(super) damped: Option<bool>,
    /// Whether the halved steps had stalled at this one.
    pub(super) stalled: bool,
    /// Whether no step along the damped direction lowered `F`.
    pub(super) rejected: bool,
}

#[cfg(test)]
thread_local! {
    /// The passes of the refits on this thread, in order, while on.
    pub(super) static TRACE: std::cell::Cell<Option<Vec<PassTrace>>> =
        const { std::cell::Cell::new(None) };
}

/// Edit the current pass's trace; nothing outside tests.
#[cfg(test)]
fn trace(f: impl FnOnce(&mut PassTrace)) {
    let mut passes = TRACE.take();
    if let Some(last) = passes.as_mut().and_then(|t| t.last_mut()) {
        f(last);
    }
    TRACE.set(passes);
}

/// Count a pass of kind `i` ([`PASS_KINDS`]); nothing outside tests.
#[inline]
fn count_pass(_i: usize) {
    #[cfg(test)]
    FIRST_KIND.with(|k| k.set(k.get().or(Some(_i))));
    #[cfg(test)]
    PASS_KINDS.with(|c| {
        let mut v = c.get();
        v[_i] += 1;
        c.set(v);
    });
}

/// Whether tests requested running the refit loop to [`REFIT_PASSES`].
#[inline]
fn force_cap() -> bool {
    #[cfg(test)]
    {
        FORCE_CAP.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Halvings of a Newton step before the refit reads it as one that does
/// not lower `F` ([`Robust::damped`]): `2^-40` of a step no smaller than
/// the rounding of `F`.
const MAX_HALVINGS: u32 = 40;

/// `ρ_h(r)`, the check loss at level `tau` convolved with a uniform kernel
/// of half-width `h` (the module docs).
fn smoothed_check(r: f64, h: f64, tau: f64) -> f64 {
    if r.abs() < h {
        r * r / (4.0 * h) + (tau - 0.5) * r + 0.25 * h
    } else if r > 0.0 {
        tau * r
    } else {
        (tau - 1.0) * r
    }
}

/// `ψ(r) = τ − 1{r ≤ 0}`, as the stream reads a row outside its band.
pub(super) fn psi(r: f64, tau: f64) -> f64 {
    if r > 0.0 { tau } else { tau - 1.0 }
}

impl Robust {
    /// The scale a pass draws its band in, from the residuals `r` of target
    /// `j`'s rows at their weights `v`: theirs, and where that is within the
    /// fit's own resolution the distance of their `tau`-quantile from 0
    /// ([`Self::scale_past_resolution`]).
    fn refit_scale(
        &self,
        j: usize,
        (r, v): (&[f64], &[f64]),
        (tau, width): (f64, f64),
        (dev, med): (&mut Vec<f64>, &mut Vec<(u64, f64)>),
    ) -> Option<f64> {
        let s = scale_of_quantile_into(self.cfg.huber_scale, r, v, dev, med);
        self.scale_past_resolution(j, s, || {
            let off = super::quantile_level::off_level(r, v, tau, med);
            let reach = off.abs() / width * (1.0 + 4.0 * f64::EPSILON);
            (self.cfg.huber_scale == HuberScale::Mad).then_some((off, Some(reach)))
        })
    }

    /// The refit of target `j` (the module docs): the converged smoothed
    /// check-loss fit of its buffered rows, the sums rebuilt at it, the
    /// scale from its residuals, and the target's own slot solved from the
    /// rebuilt sums if a solve had fit it -- no other target's, and the
    /// cadence left as it stands. One that no solve has fit keeps waiting
    /// for its first, which then reads the rebuilt sums.
    #[inline(never)]
    pub(super) fn refit_quantile(&mut self, j: usize, tau: f64) {
        let nf = self.cfg.n_features;
        let held = self.refit[j].take();
        let rows = Rows::new(&held.rows, &held.ages, nf);
        let n = rows.len();
        let v = rows.decayed_weights();
        let vs = rows.scale_weights();
        let k = self.cfg.k_total();
        let kf = k as f64;
        // True Kish effective sample size `(sum v_i)^2 / (sum v_i^2)` over the
        // buffered decayed weights.
        let n_kish = kish_of_weights(&v);
        let trying = self.adaptive_try(n);
        let Some(Drawn { width, tau }) = self.refit_band(tau, n_kish) else {
            // Still the warm-up's least squares: the stream's sums are the
            // batch fit's. An adaptive try waits for the next; a refit's
            // last leaves them, its scale the sketch from the one-pass
            // residuals held.
            if trying {
                let e = held.resid.clone().unwrap_or_default();
                let signed = held.signed;
                let cap = self.refit_cap();
                self.refit[j].reopen_as(held, &e, nf, cap, signed);
                return;
            }
            self.scale_from_held(j, &held);
            return;
        };
        let intercept = self.cfg.fit_intercept;
        let fitted_before = self.fitted(j);
        let mut beta: Option<Vec<f64>> = if fitted_before {
            self.beta.as_ref().map(|b| b[j].clone())
        } else {
            None
        };
        let mut z = vec![0.0; k];
        let mut r = vec![0.0; n];
        let mut dev_buf = Vec::with_capacity(n);
        let mut med_buf = Vec::with_capacity(n);
        // The passes' factor jitters are the refit's, not failures of the
        // fit, as in `huber`'s refit.
        let failures = self.solve_failures;
        let (mut passes, mut solved) = (0u32, false);
        // The fit a pass replaced, whose vector the next pass writes over.
        let mut spare = Vec::new();
        // The last pass's kind and the move it made ([`Self::refit_done`]).
        let mut last: Option<(usize, f64)> = None;
        // Consecutive damped-step move tracker so a line-search floor cannot
        // spin to the pass cap while leaving full steps bit-identical.
        let mut last_damped: Option<(usize, f64)> = None;
        // Band-freeze state: freeze `h` once the recomputed band oscillates,
        // collapses geometrically onto a point-mass face, or reaches half
        // the pass budget so the remaining passes minimize fixed-`h` convex
        // `F_h`.
        let mut h_frozen: Option<f64> = None;
        let mut last_h: Option<f64> = None;
        let mut s0: Option<f64> = None;
        let mut prev_s: Option<f64> = None;
        let mut prev_h: Option<f64> = None;
        let mut prev_dh = 0.0f64;
        let mut cycle_revs = 0u32;
        // Adaptive Levenberg-Marquardt outside-row weight for sparse bands
        // (`inside < k`) once a stream stays in `Pass::Majorize`.
        let mut alpha = (kf / n_kish).min(1.0);
        let mut maj_run = 0u32;
        for pass_idx in 0..REFIT_PASSES {
            passes += 1;
            #[cfg(test)]
            TRACE.set(TRACE.take().map(|mut t| {
                t.push(PassTrace::default());
                t
            }));
            let mut scale = None;
            let pass = match &beta {
                None => Pass::LeastSquares,
                Some(b) => {
                    for (i, ri) in r.iter_mut().enumerate() {
                        let e = rows.y(i) - crate::solve::dot_aug_inline(b, rows.x(i), intercept);
                        *ri = self.resolved(j, e);
                    }
                    let h_opt = if let Some(h) = h_frozen {
                        Some(h)
                    } else {
                        let s_opt = self.refit_scale(
                            j,
                            (&r, &vs),
                            (tau, width),
                            (&mut dev_buf, &mut med_buf),
                        );
                        let s_opt = s_opt.or_else(|| {
                            if prev_h.is_some() {
                                None
                            } else if self.cfg.huber_scale == HuberScale::Mad {
                                scale_of_quantile_into(
                                    HuberScale::Rms,
                                    &r,
                                    &vs,
                                    &mut dev_buf,
                                    &mut med_buf,
                                )
                            } else {
                                None
                            }
                        });
                        #[cfg(test)]
                        trace(|t| t.s = s_opt);
                        match s_opt {
                            Some(s) => {
                                let h = s * width;
                                let s0_val = *s0.get_or_insert(s);
                                if s <= REFIT_TOL * s0_val
                                    && prev_s.is_some_and(|ps| s > SCALE_COLLAPSE_RATIO * ps)
                                {
                                    h_frozen = Some(h);
                                }
                                if let Some(ph) = prev_h {
                                    let dh = h - ph;
                                    if dh * prev_dh < 0.0 && dh.abs() >= 0.99 * prev_dh.abs() {
                                        cycle_revs += 1;
                                    } else if dh != 0.0 {
                                        cycle_revs = 0;
                                    }
                                    if dh != 0.0 {
                                        prev_dh = dh;
                                    }
                                }
                                prev_h = Some(h);
                                prev_s = Some(s);
                                if cycle_revs >= H_FREEZE_CYCLE_REVERSALS
                                    || pass_idx >= H_FREEZE_PASS
                                {
                                    h_frozen = Some(h);
                                }
                                Some(h)
                            }
                            None => {
                                if let Some(ph) = prev_h {
                                    h_frozen = Some(ph);
                                    Some(ph)
                                } else {
                                    None
                                }
                            }
                        }
                    };
                    match h_opt {
                        None => Pass::LeastSquares,
                        Some(h) => {
                            last_h = Some(h);
                            scale = Some(h / width);
                            let inside = kish_of_weights_where(&v, |i| r[i].abs() < h);
                            if inside < kf {
                                Pass::Majorize(h)
                            } else {
                                Pass::Newton(h)
                            }
                        }
                    }
                }
            };
            let mut pass = pass;
            let mut replayed = false;
            if let Pass::Newton(h) = pass {
                self.replay_rows(j, &rows, &mut z, |i| stream_row(&rows, &r, i, h, tau));
                if self.band_misses_active_feature(j) {
                    pass = Pass::Majorize(h);
                } else {
                    replayed = true;
                }
            }
            let kind = match pass {
                Pass::LeastSquares => 0,
                Pass::Newton(_) => 1,
                Pass::Majorize(_) => 2,
            };
            if matches!(pass, Pass::Majorize(_)) {
                maj_run += 1;
            } else {
                maj_run = 0;
            }
            let accel_maj = matches!(pass, Pass::Majorize(_)) && maj_run >= MAJORIZE_ACCEL_RUN;
            count_pass(kind);
            #[cfg(test)]
            trace(|t| {
                t.h = match pass {
                    Pass::LeastSquares => None,
                    Pass::Newton(h) | Pass::Majorize(h) => Some(h),
                };
                t.frozen = h_frozen.is_some();
                t.kind = kind;
                t.accel = accel_maj;
                t.alpha = alpha;
            });
            if !replayed {
                match pass {
                    Pass::LeastSquares => self.replay_rows(j, &rows, &mut z, |i| RowUpdate::Fit {
                        w: rows.w(i),
                        target: rows.y(i),
                    }),
                    Pass::Newton(_) => unreachable!("handled above"),
                    Pass::Majorize(h) if accel_maj => {
                        let pass_alpha = if (2.0 * h / alpha).is_finite() {
                            alpha
                        } else {
                            1.0
                        };
                        #[cfg(test)]
                        trace(|t| (t.blended, t.alpha) = (true, pass_alpha));
                        self.replay_rows(j, &rows, &mut z, |i| {
                            blended_row(&rows, &r, i, h, tau, pass_alpha)
                        });
                    }
                    Pass::Majorize(h) => {
                        self.replay_rows(j, &rows, &mut z, |i| majorizer_row(&rows, &r, i, h, tau));
                    }
                }
            }
            let mut next = std::mem::take(&mut spare);
            next.clear();
            next.resize(k, 0.0);
            let mut sc = std::mem::take(&mut self.scratch);
            let solved_pass = if intercept {
                self.solve_centred(&mut sc, k, j, 0, &mut next)
            } else {
                self.solve_through_origin(&mut sc, j, 0, &mut next)
            };
            // The passes read no data shares: the factor is a spare.
            let Some(shares) = solved_pass else {
                self.scratch = sc;
                break;
            };
            self.take_resolution(&mut sc, j, (shares.as_ref(), &next), false);
            if let Some(sys) = shares {
                sc.give(sys.factor);
            }
            self.scratch = sc;
            solved = true;
            let done = self.refit_done(&rows, beta.as_deref(), &next, scale, kind, &mut last);
            #[cfg(test)]
            trace(|t| t.done = done);
            match (pass, beta.take()) {
                (Pass::Newton(h), Some(b)) | (Pass::Majorize(h), Some(b))
                    if !done && (accel_maj || matches!(pass, Pass::Newton(_))) =>
                {
                    match self.damped_step(j, &rows, &v, &r, &b, next, h, tau) {
                        Some((c, halved)) => {
                            #[cfg(test)]
                            trace(|t| t.damped = Some(halved));
                            let damped_done = if halved {
                                self.damped_done(&rows, &b, &c, scale, kind, &mut last_damped)
                            } else {
                                last_damped = None;
                                false
                            };
                            #[cfg(test)]
                            trace(|t| t.stalled = damped_done);
                            spare = b;
                            beta = Some(c);
                            if accel_maj {
                                alpha = if halved {
                                    (alpha * 2.0).min(1.0)
                                } else {
                                    (alpha * 0.25).max(BLEND_ALPHA_MIN)
                                };
                            }
                            if damped_done && !force_cap() {
                                break;
                            }
                        }
                        None => {
                            #[cfg(test)]
                            trace(|t| (t.damped, t.rejected) = (Some(true), true));
                            beta = Some(b);
                            if !force_cap() {
                                break;
                            }
                        }
                    }
                }
                (_, old) => {
                    last_damped = None;
                    if let Some(old) = old {
                        spare = old;
                    }
                    beta = Some(next);
                    if done && !force_cap() {
                        break;
                    }
                }
            }
        }
        self.solve_failures = failures;
        self.refit[j].ran(passes);
        let Some(b) = beta.filter(|_| solved) else {
            if trying {
                let e = held.resid.clone().unwrap_or_default();
                let signed = held.signed;
                let cap = self.refit_cap();
                self.refit[j].reopen_as(held, &e, nf, cap, signed);
                return;
            }
            self.refit[j].fail();
            self.solve_failures += 1;
            self.scale_from_held(j, &held);
            return;
        };
        // A refit that took every pass is counted, as `huber`'s is: its fit
        // stands, the last pass's. An adaptive try's is not: it waits.
        let ran_to_cap = self.refit[j].status().ran_to_cap();
        if ran_to_cap && !trying {
            self.solve_failures += 1;
        }
        for (i, ri) in r.iter_mut().enumerate() {
            *ri = self.resolved(j, rows.y(i) - fitted(&b, rows.x(i), intercept));
        }
        let rebuild_h = h_frozen
            .or_else(|| {
                self.refit_scale(j, (&r, &vs), (tau, width), (&mut dev_buf, &mut med_buf))
                    .map(|s| s * width)
            })
            .or(last_h);
        match rebuild_h {
            Some(h) => {
                let inside = kish_of_weights_where(&v, |i| r[i].abs() < h);
                self.rebuild_sums(
                    j,
                    (&rows, &v),
                    (&b, &r),
                    (h, width, tau),
                    (inside < kf, &mut z),
                );
            }
            None => {
                self.replay_rows(j, &rows, &mut z, |i| RowUpdate::Fit {
                    w: rows.w(i),
                    target: rows.y(i),
                });
                self.rescale(j, &rows, |i| v[i]);
            }
        }
        let scale = rebuild_quantile_scale(&rows, self.iqr.get(j), |i| r[i]);
        self.sig2[j] = scale.sig2;
        self.wsig[j] = scale.wsig;
        if let Some(q) = scale.iqr {
            self.iqr[j] = q;
        }
        // The band system the passes kept is of the sums before the last
        // replay: the next solve or nudge builds it again.
        *self.systems.slot(self.cfg.n_targets, j) = None;
        self.resolve_target(j, fitted_before);
        // The rows go, and the level is read from the store from here.
        self.level_from(j, &rows);
        // An adaptive try whose fit its rows do not settle hands them back,
        // its fit and scale standing for the rows until the next try.
        if trying && (ran_to_cap || !self.try_settled(&rows, &b)) {
            let cap = self.refit_cap();
            self.refit[j].reopen_as(held, &r, nf, cap, true);
        }
    }

    /// The band a refit of `n` rows by Kish's size draws, which is the
    /// stream's ([`Robust::row_band`]); `None` where the stream takes
    /// least-squares rows.
    fn refit_band(&self, tau: f64, n: f64) -> Option<Drawn> {
        if self.cfg.huber_scale == HuberScale::Mad {
            return self.band(tau).drawn_at(n);
        }
        // Saved under the scale that does not track the residuals' signs:
        // no level is served, and the band is the one it was saved under.
        (n >= WARM_ROWS * self.cfg.k_total() as f64).then(|| Drawn {
            width: quantile_width(self.cfg.quantile_eps, self.cfg.k_total(), n),
            tau,
        })
    }

    /// Whether the refit stops after a pass of kind `kind` from `before` to
    /// `after`: its move, the largest move of a buffered row's fitted value,
    /// is at most [`REFIT_TOL`] of the pass's scale -- or, past that, inside
    /// the band rounding alone can leave moving, a few hundred units in the
    /// last place of the fitted values' terms ([`REFIT_ROUNDING`]), and no
    /// smaller than half the last pass's of the same kind. Passes that are
    /// still converging shrink their moves; rounding does not. A state saved
    /// before it (`warm_by_variance` false) keeps [`converged`]'s, to the bit.
    fn refit_done(
        &self,
        rows: &Rows<'_>,
        before: Option<&[f64]>,
        after: &[f64],
        scale: Option<f64>,
        kind: usize,
        last: &mut Option<(usize, f64)>,
    ) -> bool {
        let intercept = self.cfg.fit_intercept;
        if !self.warm_by_variance {
            return converged(rows, intercept, before, after, scale);
        }
        let Some(before) = before else {
            *last = None;
            return false;
        };
        let (moved, size) = pass_move(rows, intercept, before, after);
        let tol = REFIT_TOL * scale.unwrap_or(0.0);
        let stopped = match *last {
            Some((k, prev)) => k == kind && moved >= 0.5 * prev,
            None => false,
        };
        *last = Some((kind, moved));
        moved <= tol || (moved <= tol + REFIT_ROUNDING * size && stopped)
    }

    /// Whether consecutive halved steps have stalled at the line-search floor:
    /// the accepted damped move `pass_move(before, after)` is inside `tol +
    /// REFIT_ROUNDING * size` and no longer shrinking (`moved >= 0.5 * prev`).
    /// Requiring two consecutive halved steps prevents a single heavily damped
    /// step on an ill-conditioned band Gram from stopping prematurely while
    /// preventing an infinite loop when the undamped proposal stays above `tol`.
    fn damped_done(
        &self,
        rows: &Rows<'_>,
        before: &[f64],
        after: &[f64],
        scale: Option<f64>,
        kind: usize,
        last_damped: &mut Option<(usize, f64)>,
    ) -> bool {
        if !self.warm_by_variance {
            return false;
        }
        let (moved, size) = pass_move(rows, self.cfg.fit_intercept, before, after);
        let tol = REFIT_TOL * scale.unwrap_or(0.0);
        let stopped = match *last_damped {
            Some((k, prev)) => k == kind && moved >= 0.5 * prev,
            None => false,
        };
        *last_damped = Some((kind, moved));
        moved <= tol + REFIT_ROUNDING * size && stopped
    }

    /// The Newton (or blended) step from `b` to `next` at the band `h`,
    /// halved until the penalized smoothed loss `F` (the module docs) does
    /// not rise past its rounding: `next` itself where the full step does
    /// not.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn damped(
        &self,
        j: usize,
        rows: &Rows<'_>,
        v: &[f64],
        r: &[f64],
        b: &[f64],
        next: Vec<f64>,
        h: f64,
        tau: f64,
    ) -> Option<Vec<f64>> {
        let (mut s, mut keep, mut step) = (Vec::new(), Vec::new(), Vec::new());
        self.damped_step_with(j, rows, v, r, b, next, h, tau, &mut s, &mut keep, &mut step)
            .map(|(c, _)| c)
    }

    /// Line search along `b -> next` on `F_h` returning `(accepted, halved)`.
    /// Reuses `self.scratch` buffers so damped passes allocate no scale or step
    /// vectors.
    #[allow(clippy::too_many_arguments)]
    fn damped_step(
        &mut self,
        j: usize,
        rows: &Rows<'_>,
        v: &[f64],
        r: &[f64],
        b: &[f64],
        next: Vec<f64>,
        h: f64,
        tau: f64,
    ) -> Option<(Vec<f64>, bool)> {
        let mut sc = std::mem::take(&mut self.scratch);
        let res = self.damped_step_with(
            j,
            rows,
            v,
            r,
            b,
            next,
            h,
            tau,
            &mut sc.s,
            &mut sc.keep,
            &mut sc.inv_s,
        );
        self.scratch = sc;
        res
    }

    /// Line search along `b -> next` on `F_h` returning `(accepted, halved)`.
    /// See [`Self::damped`] for the rounding-free `ΔF` formulation.
    #[allow(clippy::too_many_arguments)]
    fn damped_step_with(
        &self,
        j: usize,
        rows: &Rows<'_>,
        v: &[f64],
        r: &[f64],
        b: &[f64],
        next: Vec<f64>,
        h: f64,
        tau: f64,
        s: &mut Vec<f64>,
        keep: &mut Vec<usize>,
        step: &mut Vec<f64>,
    ) -> Option<(Vec<f64>, bool)> {
        let intercept = self.cfg.fit_intercept;
        self.band_scales_into(j, s, keep);
        // A refined solve steps toward the loss's own minimum, so the loss
        // alone judges its step.
        let pen_weight = if self.ridge_by_curvature {
            0.0
        } else {
            self.wj[j] * self.cfg.ridge / (4.0 * h)
        };
        let off = usize::from(intercept);
        step.resize(b.len(), 0.0);
        // `ΔF` from `b` to `c`, and the size of its terms (its slack's unit).
        let mut change = |c: &[f64]| -> (f64, f64) {
            for ((d, &q), &p) in step.iter_mut().zip(c).zip(b) {
                *d = q - p;
            }
            let (mut f, mut size) = (0.0, 0.0);
            for (i, &vi) in v.iter().enumerate() {
                let (t, m) = check_change(
                    r[i],
                    crate::solve::dot_aug_inline(step, rows.x(i), intercept),
                    h,
                    tau,
                );
                f += vi * t;
                size += vi * m;
            }
            // `Σ s² (c² − b²) = Σ s² (c − b)(c + b)`, in the slopes' units.
            let (mut pen, mut pen_size) = (0.0, 0.0);
            for &i in keep.iter() {
                let t = s[i] * s[i] * step[i + off] * (c[i + off] + b[i + off]);
                pen += t;
                pen_size += t.abs();
            }
            (f + pen * pen_weight, size + pen_size * pen_weight)
        };
        let slack = |size: f64| 64.0 * f64::EPSILON * size;
        let (f, size) = change(&next);
        if f <= slack(size) {
            return Some((next, false));
        }
        count_pass(3);
        let mut t = 1.0;
        let mut out = next.clone();
        for _ in 0..MAX_HALVINGS {
            t *= 0.5;
            for ((o, &p), &q) in out.iter_mut().zip(b).zip(&next) {
                *o = p + t * (q - p);
            }
            let (f, size) = change(&out);
            if f <= slack(size) {
                return (f < 0.0).then_some((out, true));
            }
        }
        None
    }
}

/// `ρ_h(r − d) − ρ_h(r)`, the change of one row's smoothed check loss when
/// its fitted value moves by `d`, and the size of its terms, which bounds
/// its rounding. Where `r` and `r − d` share a piece the change is `d`
/// times that piece's mean slope, `−d · ((r + r')/4h + τ − ½)` inside the
/// band and `−d · τ` or `−d · (τ − 1)` outside it; across pieces it is the
/// difference of the two losses, each in the residuals' units.
fn check_change(r: f64, d: f64, h: f64, tau: f64) -> (f64, f64) {
    let after = r - d;
    let piece = |e: f64| {
        if e.abs() < h {
            0
        } else if e > 0.0 {
            1
        } else {
            2
        }
    };
    match (piece(r), piece(after)) {
        (0, 0) => {
            let mean = (r + after) / (4.0 * h);
            (
                -d * (mean + (tau - 0.5)),
                d.abs() * (mean.abs() + (tau - 0.5).abs()),
            )
        }
        (1, 1) => (-d * tau, (d * tau).abs()),
        (2, 2) => (-d * (tau - 1.0), (d * (tau - 1.0)).abs()),
        _ => {
            let (p, q) = (smoothed_check(after, h, tau), smoothed_check(r, h, tau));
            (p - q, p.abs() + q.abs())
        }
    }
}

/// Row `i` in the majorizer's step from a fit whose residuals are `r`, at
/// the band `h`: a least-squares row at its weight and the target `z'β +
/// 2h·ρ_h'(r)`, `ρ_h'(r) = r/2h + τ − ½` inside the band and `ψ(r)` outside
/// it (the module docs).
fn majorizer_row(rows: &Rows<'_>, r: &[f64], i: usize, h: f64, tau: f64) -> RowUpdate {
    let step = if r[i].abs() < h {
        r[i] + 2.0 * h * (tau - 0.5)
    } else {
        2.0 * h * psi(r[i], tau)
    };
    RowUpdate::Fit {
        w: rows.w(i),
        target: rows.y(i) - r[i] + step,
    }
}

/// Row `i` in a Levenberg-Marquardt blended Newton step when the band holds
/// fewer than `k` rows: exact band curvature on inside rows and `alpha`-scaled
/// data-Gram curvature on outside rows with target `z'β + (2h / alpha) · ψ(r)`,
/// preserving the exact gradient of `F_h` while remaining strictly SPD and
/// matching `damped_step`'s penalty weight.
fn blended_row(rows: &Rows<'_>, r: &[f64], i: usize, h: f64, tau: f64, alpha: f64) -> RowUpdate {
    if r[i].abs() < h {
        RowUpdate::Fit {
            w: rows.w(i),
            target: rows.y(i) + 2.0 * h * (tau - 0.5),
        }
    } else {
        RowUpdate::Fit {
            w: alpha * rows.w(i),
            target: rows.y(i) - r[i] + (2.0 * h / alpha) * psi(r[i], tau),
        }
    }
}

/// Row `i` as the stream takes it against a fit whose residuals are `r`, at
/// the band `h`: inside it a least-squares row at target `y + 2h(τ − ½)`,
/// outside it a nudge `w · 2h · ψ(r)` (fixed-width refit pass).
fn stream_row(rows: &Rows<'_>, r: &[f64], i: usize, h: f64, tau: f64) -> RowUpdate {
    if r[i].abs() < h {
        RowUpdate::Fit {
            w: rows.w(i),
            target: rows.y(i) + 2.0 * h * (tau - 0.5),
        }
    } else {
        RowUpdate::Nudge {
            nudge: rows.w(i) * 2.0 * h * psi(r[i], tau),
        }
    }
}

/// Unit-score scaled counterpart to [`stream_row`] for rebuilding the online
/// sums after the refit converges: divides in-band weight and out-of-band nudge
/// by `2 * width` so refitted rows share the exact objective weighting of
/// subsequent online rows whose bandwidth continues to shrink.
pub(super) fn stream_row_scaled(
    rows: &Rows<'_>,
    r: &[f64],
    i: usize,
    h: f64,
    width: f64,
    tau: f64,
) -> RowUpdate {
    if r[i].abs() < h {
        RowUpdate::Fit {
            w: rows.w(i) / (2.0 * width),
            target: rows.y(i) + 2.0 * h * (tau - 0.5),
        }
    } else {
        RowUpdate::Nudge {
            nudge: rows.w(i) * (h / width) * psi(r[i], tau),
        }
    }
}

/// Unit-score scaled counterpart to [`majorizer_row`] for rebuilding the online
/// sums when the refitted band holds fewer than `k` rows.
pub(super) fn majorizer_row_scaled(
    rows: &Rows<'_>,
    r: &[f64],
    i: usize,
    h: f64,
    width: f64,
    tau: f64,
) -> RowUpdate {
    let step = if r[i].abs() < h {
        r[i] + 2.0 * h * (tau - 0.5)
    } else {
        2.0 * h * psi(r[i], tau)
    };
    RowUpdate::Fit {
        w: rows.w(i) / (2.0 * width),
        target: rows.y(i) - r[i] + step,
    }
}

#[cfg(test)]
#[path = "quantile_refit_unit_tests.rs"]
mod unit_tests;

#[cfg(test)]
#[path = "quantile_refit_stop_tests.rs"]
mod stop_tests;

#[cfg(test)]
#[path = "quantile_refit_path_tests.rs"]
mod path_tests;

#[cfg(test)]
#[path = "quantile_refit_band_tests.rs"]
mod band_tests;
