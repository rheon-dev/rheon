//! `glm`'s solve schedule, `solve_every` and `max_rows_between_solves`
//! (docs/PLAN.md task 607): the coefficients held between solves, as
//! `ewridge`'s and `expectile`'s are, each row scored at the last solve's
//! fit.
//!
//! **The block.** Once a target's level is identified and its refit has run
//! or been given up, a row of weight `w` is scored at the held fit `β`
//! (`η = x̃'β`, its Fisher weight `W` and score `s`), `G` takes `c x̃x̃'`, `c
//! = w W`, as on every row, and the row's step joins a decayed sum:
//!
//! ```text
//! e ← λ e + κ m x̃          m = s, or s' under the second-order term
//! ```
//!
//! `κ` the scale the row's own guards give its step (`max_step`, the log
//! link's exact upward step), read as the per-row path reads them but from
//! the factor of the last solve, `a = (G_last + P_last)⁻¹ x̃` and `q =
//! x̃'a`, two triangular solves: that is the variance of the fit that scored
//! the row, so the second-order term's `v` is the right one, and `q` at
//! least the per-row path's, so each row is held as if it stepped alone.
//! The per-row path's `q' = q/(1 + c q)` and `a' = a/(1 + c q)` (the row in
//! `G`, by Sherman-Morrison) are what the guards' formulas take. The rows'
//! leverages there, `c q`, summed and decayed as `e` is, are the share of
//! the fit's information the block holds, `L`, of about `k` the whole fit
//! holds; once it reaches `k` [`SHARE_LINE`] a solve comes due whatever the clock, since past it one
//! step from the held fit no longer stands for the rows' own steps.
//!
//! **The solve**, on the rows the schedule names: the fit re-solved at the
//! penalty the features have moved it to since the last solve, `P`, then
//! the block's step,
//!
//! ```text
//! (G + P + H) β' = (G + P_last + H) β,      β'' = β' + (G + P)⁻¹ e
//! ```
//!
//! `H` the intercept's hold ([`intercept_hold`]), and `e`, `P_last` and the
//! factor of `G + P` kept for the next block. Without decay and a fixed
//! penalty this is `(G + P) β'' = Σ c z x̃`, `z` the working response: one
//! Fisher-scoring pass over the block, every row's curvature frozen at the
//! fit that scored it, as on the per-row path. The inverse and power links
//! are refused under a cadence: their row step is an exact minimisation
//! that keeps the fit in the link's domain, and a fit held outside it
//! would give no mean for a whole period.

use serde::{Deserialize, Serialize};

use super::{
    RESCALE_MIN_G00, RowGuard, WAITING_CAP, at, factor_ridged, intercept_hold, penalties_into,
    row_variance, solve_held, solve_ridged,
};
use crate::since::Since;

/// One target's block since its last solve.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Held {
    /// The factor of `G + P_last` (lower triangle, packed as `G`), with the
    /// intercept held where the unheld system had none ([`super::solve_held`]).
    pub(super) factor: Vec<f64>,
    /// The penalty the last solve read, the intercept's hold included where
    /// it was held.
    pub(super) pen: Vec<f64>,
    /// `e`, the block's decayed steps.
    pub(super) score: Vec<f64>,
    /// A row has joined the block since the last solve.
    #[serde(default, skip_serializing_if = "super::is_false")]
    pub(super) stale: bool,
    /// `L = Σ λ^age c q`, the block's rows' leverages at the last solve's
    /// factor, decayed as `e` is: the share of the fit's information the
    /// block holds, which brings a solve due at [`SHARE_LINE`].
    #[serde(default, skip_serializing_if = "super::is_zero")]
    pub(super) info: f64,
}

/// The block's information share at which its solve comes due whatever the
/// clock, times the fit's `k` coefficients (its leverages sum to about `k`):
/// the adaptive refit's line for a determined fit, 1/16. A block past it holds enough of the fit's
/// information that one Fisher step from the held fit no longer stands for
/// the rows' own steps: a burst of 3,000 rows at `e` times the stream's
/// mean inside one period of 50 clock units carried a Poisson intercept
/// 0.4 past the truth in one step.
pub(super) const SHARE_LINE: f64 = super::ADAPTIVE_H_CUT;

/// Where a `solve_every` cadence stands ([`super::GlmCfg::scheduled`]), as
/// `expectile`'s: the clock since the last solve on the rows' stamps, the
/// rows with weight and the weight learned since, the first period's mark,
/// and each target's block, `None` until the target joins the cadence.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Schedule {
    pub(super) since: Since,
    pub(super) rows: u32,
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub(super) weight: f64,
    #[serde(default, skip_serializing_if = "super::is_false")]
    pub(super) first_period: bool,
    pub(super) held: Vec<Option<Held>>,
}

impl Schedule {
    pub(super) fn new(m: usize) -> Self {
        Self {
            held: vec![None; m],
            ..Self::default()
        }
    }

    /// Whether the state's shape is its settings': a block a target, each
    /// of `k` coefficients, every number one a stream writes.
    pub(super) fn sound(&self, m: usize, k: usize) -> bool {
        self.held.len() == m
            && self.weight.is_finite()
            && self.weight >= 0.0
            && self.held.iter().flatten().all(|h| {
                h.factor.len() == k * (k + 1) / 2
                    && h.pen.len() == k
                    && h.score.len() == k
                    && h.factor
                        .iter()
                        .chain(&h.pen)
                        .chain(&h.score)
                        .all(|v| v.is_finite())
                    // Infinite where an earlier build let it pass the largest double.
                    && h.info >= 0.0
            })
    }
}

/// `x = L⁻ᵀ L⁻¹ b` for the packed lower factor `l`.
fn solve_factor(l: &[f64], k: usize, b: &[f64], x: &mut Vec<f64>) {
    x.clear();
    x.extend_from_slice(b);
    for i in 0..k {
        let mut s = x[i];
        for m in 0..i {
            s -= l[at(i, m)] * x[m];
        }
        x[i] = s / l[at(i, i)];
    }
    for i in (0..k).rev() {
        let mut s = x[i];
        for m in i + 1..k {
            s -= l[at(m, i)] * x[m];
        }
        x[i] = s / l[at(i, i)];
    }
}

impl super::Glm {
    /// Whether target `j` is on the cadence: a schedule, its level
    /// identified and its refit run or given up.
    pub(super) fn on_cadence(&self, j: usize) -> bool {
        self.schedule.is_some()
            && !self.waits(j)
            && self.refit.get(j).is_none_or(|r| r.done)
            && self.cfg.link.defined_at_zero()
    }

    /// Target `j`'s factor of `G + P` at the penalty in `work.pen`, into a
    /// new block: the target joins the cadence at its fit as it stands.
    /// `false` where `G + P` has no factor, the intercept held or not.
    fn join(&mut self, j: usize) -> bool {
        let k = self.cfg.k_total();
        let mut pen = self.work.pen.clone();
        let mut factor = Vec::new();
        if !factor_ridged(&self.gram[j], &pen, k, &mut factor) {
            if !(self.cfg.fit_intercept && pen.first() == Some(&0.0)) {
                return false;
            }
            pen[0] = self.ridge_row(j);
            if !factor_ridged(&self.gram[j], &pen, k, &mut factor) {
                return false;
            }
        }
        if let Some(sc) = self.schedule.as_mut() {
            sc.held[j] = Some(Held {
                factor,
                pen,
                score: vec![0.0; k],
                stale: false,
                info: 0.0,
            });
        }
        true
    }

    /// Target `j`'s row on the cadence (the module docs): `G` takes the
    /// row, and its guarded step joins the block. `teaching` is its target
    /// in the family's support on a row of positive weight, `eta` its `η`
    /// at the held fit, `lam` the row's decay (`G` already decayed).
    pub(super) fn cadence_row(
        &mut self,
        j: usize,
        eta: f64,
        teaching: Option<f64>,
        weight: f64,
        lam: f64,
    ) {
        let k = self.cfg.k_total();
        if let Some(h) = self.schedule.as_mut().and_then(|s| s.held[j].as_mut()) {
            h.score.iter_mut().for_each(|v| *v *= lam);
            h.info *= lam;
        }
        let Some(t) = teaching else {
            return;
        };
        let fam = self.cfg.family();
        let Some(wk) = fam.working(eta, t) else {
            return;
        };
        if self.schedule.as_ref().is_some_and(|s| s.held[j].is_none()) && !self.join(j) {
            self.solve_failures += 1;
            return;
        }
        let c = weight * wk.w;
        let s = weight * wk.score;
        let xt = &self.work.x;
        // `G` takes the row only where it and its score are finite, as on
        // the per-row path: one huge row's would freeze its direction.
        let fits = s.is_finite() && xt.iter().all(|v| (c * v * v).is_finite());
        if !fits {
            return;
        }
        let held = self.schedule.as_ref().and_then(|s| s.held[j].as_ref());
        let Some(held) = held else { return };
        let mut a = std::mem::take(&mut self.work.d);
        solve_factor(&held.factor, k, xt, &mut a);
        let q: f64 = xt.iter().zip(&a).map(|(u, v)| u * v).sum();
        let shrink = 1.0 + c * q;
        let qp = q / shrink;
        let second = self.second_order(j, &wk, weight, lam);
        #[cfg(test)]
        let second = second.filter(|_| !self.work.first_order);
        let guard = RowGuard::for_row(&fam, &wk, t, weight, super::variance_power(&fam));
        let (mult, guard) = match second {
            Some(so) => {
                let after: Vec<f64> = a.iter().map(|v| v / shrink).collect();
                let p0 = held.pen[0];
                let v = row_variance(qp, c, &after, &held.pen, p0, so.rho);
                let half = 0.5 * so.mu2 * v;
                (s - so.w * half, guard.map(|g| g.with_second_order(half)))
            }
            None => (s, guard),
        };
        let moved = mult * qp;
        let waiting = self.refit.get(j).is_some_and(|r| r.over_budget);
        let cap = if waiting {
            self.cfg.max_step.min(WAITING_CAP)
        } else {
            self.cfg.max_step
        };
        let capped = moved.abs() > cap;
        let mut scale = if capped { cap / moved.abs() } else { 1.0 };
        #[cfg(test)]
        let guard = guard.filter(|_| !self.work.unguarded);
        if let Some(g) = guard.filter(|_| !waiting)
            && let Some(next_scale) = g.scale(moved, capped, scale, qp, c)
        {
            scale = next_scale;
            self.work.guarded += 1;
        }
        let step = scale * mult;
        if !step.is_finite() {
            self.work.d = a;
            return;
        }
        let curv = self.rereads(j);
        let g = &mut self.gram[j];
        for i in 0..k {
            let cx = c * xt[i];
            for (m, xm) in xt.iter().enumerate().take(i + 1) {
                g[at(i, m)] += cx * xm;
            }
        }
        // The past rows' curvature re-read at the fit the row's step moves
        // to, a row at a time (the `curvature` module): `G ← σ G'` from the
        // row's own score, and the block's steps `e ← σ e`, so the solve's
        // `(G + P)⁻¹ e` is the block's Newton step at `G` over the product
        // of the `σ`s and the penalty over it, as on the per-row path.
        let sigma = curv.and_then(|e| super::curvature::scale(e, s, g));
        if let Some(sigma) = sigma {
            g.iter_mut().for_each(|v| *v *= sigma);
        }
        if let Some(h) = self.schedule.as_mut().and_then(|s| s.held[j].as_mut()) {
            for (e, xi) in h.score.iter_mut().zip(xt) {
                *e += step * xi;
            }
            if let Some(sigma) = sigma {
                h.score.iter_mut().for_each(|v| *v *= sigma);
            }
            h.stale = true;
            // Held at the largest double, past which it is due as at it.
            h.info = (h.info + c * q).min(f64::MAX);
        }
        self.work.d = a;
    }

    /// The cadence's solve of target `j` (the module docs): the re-solve
    /// at the penalty the features have moved it to, the block's step, and
    /// the factor kept for the next block. A system with no factor is
    /// counted and moves nothing, the block kept for the next solve.
    fn cadence_solve(&mut self, j: usize) {
        let k = self.cfg.k_total();
        let nf = self.cfg.n_features;
        let Some(held) = self.schedule.as_ref().and_then(|s| s.held[j].clone()) else {
            return;
        };
        let mut pen = Vec::with_capacity(k);
        // Run after the row's sums have aged: the state's ridge is the one
        // the rows in it leave.
        let ridge = self.ridge_now(j);
        penalties_into(
            &self.cfg,
            ridge,
            &self.x_square[j * nf..(j + 1) * nf],
            &mut pen,
        );
        let hold = if self.cfg.fit_intercept {
            intercept_hold(ridge, self.gram[j][0])
        } else {
            0.0
        };
        let (mut l, mut d) = (Vec::new(), Vec::new());
        // The re-solve: `β' = β − (G + P + H)⁻¹ Λ (P − P_last) β`, scaling
        // only the rows' share `Λ` while the `(1 − Λ)` decay-pull stays
        // anchored at `β`, with the intercept's own hold where needed.
        let share = self.rows_share_of(j);
        let moved: Vec<f64> = if share == 0.0 {
            Vec::new()
        } else {
            pen.iter()
                .zip(&held.pen)
                .zip(&self.beta[j])
                .enumerate()
                .map(|(i, ((p, q), b))| {
                    // The intercept takes no penalty to move; a hold the last
                    // solve needed is the system's, not the objective's.
                    if i == 0 && self.cfg.fit_intercept {
                        0.0
                    } else {
                        (p - q) * b * share
                    }
                })
                .collect()
        };
        let mut beta = self.beta[j].clone();
        if moved.iter().any(|&v| v != 0.0) {
            let solved = if self.cfg.penalty_free_of_level() {
                if self.gram[j][0] >= RESCALE_MIN_G00 {
                    solve_held(&self.gram[j], &mut pen, ridge, &moved, k, &mut l, &mut d).is_some()
                } else {
                    pen[0] = ridge;
                    let ok = solve_ridged(&self.gram[j], &pen, &moved, k, &mut l, &mut d);
                    pen[0] = 0.0;
                    ok
                }
            } else {
                let mut with_hold = pen.clone();
                if self.cfg.fit_intercept {
                    with_hold[0] = hold;
                }
                solve_ridged(&self.gram[j], &with_hold, &moved, k, &mut l, &mut d)
            };
            if solved {
                for (b, v) in beta.iter_mut().zip(&d) {
                    *b -= v;
                }
            } else {
                self.solve_failures += 1;
            }
        }
        // The step, with the intercept held only where the unheld system
        // has no factor.
        let mut step_pen = pen.clone();
        let mut ok = solve_ridged(&self.gram[j], &step_pen, &held.score, k, &mut l, &mut d);
        if !ok && self.cfg.fit_intercept {
            step_pen[0] = ridge;
            ok = solve_ridged(&self.gram[j], &step_pen, &held.score, k, &mut l, &mut d);
        }
        if !ok {
            self.solve_failures += 1;
            return;
        }
        for (b, v) in beta.iter_mut().zip(&d) {
            *b += v;
        }
        if !beta.iter().all(|v| v.is_finite()) {
            self.solve_failures += 1;
            return;
        }
        self.beta[j] = beta;
        if let Some(h) = self.schedule.as_mut().and_then(|s| s.held[j].as_mut()) {
            h.factor = l;
            h.pen = step_pen;
            h.score.iter_mut().for_each(|v| *v = 0.0);
            h.stale = false;
            h.info = 0.0;
        }
    }

    /// After a row with weight: a solve of every target whose block holds a
    /// row, when one is due -- `solve_every` clock units or
    /// `max_rows_between_solves` rows with weight since the last, or in the
    /// first period the weight learned since reaching
    /// [`crate::DEFAULT_SOLVE_SHARE`] of the model's weight
    /// ([`crate::since::FirstPeriod`]).
    pub(super) fn run_cadence(&mut self) {
        let Some(sc) = self.schedule.as_mut() else {
            return;
        };
        let every = self.cfg.solve_every.unwrap_or(0.0);
        let cap = self.cfg.max_rows_between_solves.unwrap_or(u32::MAX);
        let explicit = crate::since::clock_due(&sc.since, every) || sc.rows >= cap;
        let first = sc.first_period;
        let by_weight = first && sc.weight >= crate::DEFAULT_SOLVE_SHARE * self.w_sum.max(0.0);
        // A block that holds [`SHARE_LINE`] of a fit's information brings a
        // solve whatever the clock, a share's solve as the first period's
        // are: it leaves the cadence's own clock and count where they were.
        // The fit's information is `k` in these units, its leverages
        // summing to the coefficients' count less what the penalty holds.
        let line = SHARE_LINE * self.cfg.k_total() as f64;
        let by_info = sc.held.iter().flatten().any(|h| h.info >= line);
        #[cfg(test)]
        let by_info = by_info && !self.work.no_share_solve;
        if !(explicit || by_weight || by_info) {
            return;
        }
        let period = crate::since::FirstPeriod::keep(!explicit, &sc.since, sc.rows);
        sc.since.restart();
        sc.rows = 0;
        sc.weight = 0.0;
        sc.first_period &= !(first && explicit);
        period.put_back(&mut sc.since, &mut sc.rows);
        let stale: Vec<usize> = sc
            .held
            .iter()
            .enumerate()
            .filter(|(_, h)| h.as_ref().is_some_and(|h| h.stale))
            .map(|(j, _)| j)
            .collect();
        for j in stale {
            self.cadence_solve(j);
        }
    }
}

#[cfg(test)]
#[path = "cadence_row_tests.rs"]
mod cadence_row_tests;
