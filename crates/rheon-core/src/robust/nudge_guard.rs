//! Optional condition-checked leverage, inter-solve nudge budget, solve
//! trust-region, and band-collapse guards for online `quantile` regression.
//!
//! All four settings are opt-in (`None` by default): when none is set,
//! [`Robust`] keeps no guard state and executes the unmodified code path
//! bit for bit.
//!
//! 1. **`nudge_leverage_cap` (`c_h > 0`) — Mallows outside-band leverage cap.**
//!    Down-weights outside-band score nudges whose squared Mahalanobis leverage
//!    `h_quad = u' A^-1 u` exceeds `h_cap = c_h * max(df_eff, 1.0)` by
//!    `w_x = sqrt(h_cap / h_quad)`, where `df_eff = sum_j support_coef_j` is
//!    the band system's effective degrees of freedom. Never applied to in-band
//!    curvature rows so the Hessian is never starved.
//! 2. **`nudge_budget_scale` (`c_b > 0`) — cumulative inter-solve nudge budget.**
//!    Tracks the un-solved cumulative nudge `(nudge_y, nudge_c)` added to
//!    `(ybar, cross)` between solves (scaled by `a` on in-band rows and reset
//!    at each solve or refit) and projects it onto the band-Gram `A^-1` ball
//!    `sqrt(ny^2 + nc_std' A^-1 nc_std) <= c_b * s` (`sqrt(nc_raw' A^-1 nc_raw)`
//!    through the origin) in units of the target's residual scale `s`.
//! 3. **`max_solve_step_scale` (`c_s > 0`) — Gram-metric solve trust region.**
//!    At each online solve after a target's first fit, bounds the RMS fitted
//!    move `sqrt(delta_sol' A_reg delta_sol + dy_mu^2) <= c_s * s` along the
//!    trust-region ray and re-anchors `cross` and `ybar` to the damped solution
//!    so clipped impulses cannot accumulate across solves.
//! 4. **`band_collapse_floor` (`floor in (0, 1)`) — band-collapse recovery.**
//!    Tracks a scale-invariant, expected-hits-normalized in-band EWMA
//!    `ib_ratio` (mean `1.0` at every quantile level and vanishing bandwidth,
//!    updated with rational decay `1 / (1 + w_rel * p_exp / 6)` and zero
//!    platform transcendental calls). When `ib_ratio < floor` on an outside-band
//!    Newton row, temporarily admits the row with Huber (`delta = 1.345`)
//!    least-squares curvature (and Mallows leverage capping if enabled) until
//!    in-band rows return.

use serde::{Deserialize, Serialize};

use super::quantile_band::Drawn;
use super::{Robust, RobustLoss, SolveScratch, Solved};
use crate::model::StateError;
use crate::special::{ndtri, norm_cdf};

/// Huber cutoff used during band-collapse curvature recovery (95% Gaussian
/// efficiency).
const COLLAPSE_HUBER_DELTA: f64 = 1.345;
/// Expected-in-band-hits smoothing horizon for `ib_ratio`.
const COLLAPSE_EXPECTED_HITS: f64 = 6.0;
/// Lower probability floor when normalizing `ib_ratio`.
const MIN_EXPECTED_BAND_PROB: f64 = 1e-4;

/// Opt-in numerical stability guards for online `quantile` regression.
///
/// Leaving all four fields `None` (the default) disables all guards with zero
/// state overhead and bit-identical behavior to the unguarded model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct NudgeGuardCfg {
    /// Mallows Mahalanobis leverage cap multiplier on outside-band nudges,
    /// scaled by effective degrees of freedom `h_cap = c_h * max(df_eff, 1)`.
    pub nudge_leverage_cap: Option<f64>,
    /// Cumulative inter-solve nudge budget in the band-Gram `A^-1` metric, in
    /// units of the target's residual scale `s`.
    pub nudge_budget_scale: Option<f64>,
    /// Maximum RMS fitted move per online solve in the band-Gram `A` metric,
    /// in units of the target's residual scale `s`.
    pub max_solve_step_scale: Option<f64>,
    /// Lower threshold in `(0, 1)` on the expected-hits-normalized in-band
    /// ratio below which outside-band rows enter as Huber-weighted least
    /// squares to restore Hessian curvature.
    pub band_collapse_floor: Option<f64>,
}

impl NudgeGuardCfg {
    /// Whether any guard setting is enabled.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.nudge_leverage_cap.is_some()
            || self.nudge_budget_scale.is_some()
            || self.max_solve_step_scale.is_some()
            || self.band_collapse_floor.is_some()
    }

    /// Validate all configured guard settings.
    pub fn validate(&self, prefix: &str) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        if let Some(v) = self.nudge_leverage_cap
            && !(v.is_finite() && v > 0.0)
        {
            no.refuse(format!(
                "{prefix}: nudge_leverage_cap must be finite and above 0, but it is {v}. \
                 Set nudge_leverage_cap to a positive Mahalanobis leverage multiplier (such \
                 as 6.0), or leave it out."
            ));
        }
        if let Some(v) = self.nudge_budget_scale
            && !(v.is_finite() && v > 0.0)
        {
            no.refuse(format!(
                "{prefix}: nudge_budget_scale must be finite and above 0, but it is {v}. \
                 Set nudge_budget_scale to a positive multiple of the residual scale (such \
                 as 0.35), or leave it out."
            ));
        }
        if let Some(v) = self.max_solve_step_scale
            && !(v.is_finite() && v > 0.0)
        {
            no.refuse(format!(
                "{prefix}: max_solve_step_scale must be finite and above 0, but it is {v}. \
                 Set max_solve_step_scale to a positive multiple of the residual scale (such \
                 as 0.5), or leave it out."
            ));
        }
        if let Some(v) = self.band_collapse_floor
            && !(v.is_finite() && v > 0.0 && v < 1.0)
        {
            no.refuse(format!(
                "{prefix}: band_collapse_floor must be finite, above 0, and below 1, but it \
                 is {v}. Set band_collapse_floor to a share of the expected in-band rate \
                 (such as 0.15), or leave it out."
            ));
        }
        no.finish()
    }
}

/// Serialized guard configuration and bounded per-target tracking state.
///
/// Stored inside `Option<Box<NudgeGuard>>` on [`Robust`] so unguarded models
/// carry zero extra bytes. All fields are always serialized in fixed order
/// when present so positional msgpack remains unambiguous.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct NudgeGuard {
    pub(super) cfg: NudgeGuardCfg,
    /// Per-target effective degrees of freedom `sum_j support_coef_j` from the
    /// last solve (`1.0` before the first solve). Populated iff
    /// `cfg.nudge_leverage_cap.is_some()`.
    pub(super) df_eff: Vec<f64>,
    /// Per-target cumulative un-solved nudge applied to `ybar[j]`. Populated
    /// iff `cfg.nudge_budget_scale.is_some()`.
    pub(super) nudge_y: Vec<f64>,
    /// Per-target cumulative un-solved nudge applied to `cross[j]` (`k_total`
    /// long). Populated iff `cfg.nudge_budget_scale.is_some()`.
    pub(super) nudge_c: Vec<Vec<f64>>,
    /// Per-target expected-hits-normalized in-band EWMA (mean `1.0` when
    /// healthy). Populated iff `cfg.band_collapse_floor.is_some()`.
    pub(super) ib_ratio: Vec<f64>,
}

impl NudgeGuard {
    pub(super) fn new(cfg: NudgeGuardCfg, n_targets: usize, k_total: usize) -> Self {
        Self {
            df_eff: if cfg.nudge_leverage_cap.is_some() {
                vec![1.0; n_targets]
            } else {
                Vec::new()
            },
            nudge_y: if cfg.nudge_budget_scale.is_some() {
                vec![0.0; n_targets]
            } else {
                Vec::new()
            },
            nudge_c: if cfg.nudge_budget_scale.is_some() {
                vec![vec![0.0; k_total]; n_targets]
            } else {
                Vec::new()
            },
            ib_ratio: if cfg.band_collapse_floor.is_some() {
                vec![1.0; n_targets]
            } else {
                Vec::new()
            },
            cfg,
        }
    }

    #[inline]
    pub(super) fn has_budget(&self) -> bool {
        self.cfg.nudge_budget_scale.is_some()
    }

    #[inline]
    pub(super) fn has_step_clamp(&self) -> bool {
        self.cfg.max_solve_step_scale.is_some()
    }
}

/// Normal-reference expected in-band probability `P(|Z - z_tau| < width)`
/// clamped away from zero. Uses pure-Rust `libm` via `crate::special` so it
/// is bit-identical across operating systems.
#[inline]
fn expected_band_prob(tau: f64, width: f64) -> f64 {
    let z = ndtri(tau);
    let p = norm_cdf(z + width) - norm_cdf(z - width);
    if p.is_finite() {
        p.clamp(MIN_EXPECTED_BAND_PROB, 1.0)
    } else {
        MIN_EXPECTED_BAND_PROB
    }
}

/// Outside-band Mallows Mahalanobis weight `min(1, sqrt(h_cap / h_quad))`.
#[inline]
fn mallows_weight(c_h: f64, df_eff: f64, movement: f64, fit_intercept: bool) -> f64 {
    if !movement.is_finite() {
        return 1.0;
    }
    let h_quad = if fit_intercept {
        (movement - 1.0).max(0.0)
    } else {
        movement.max(0.0)
    };
    let h_cap = c_h * df_eff.max(1.0);
    if h_quad > h_cap && h_quad > 0.0 {
        (h_cap / h_quad).sqrt()
    } else {
        1.0
    }
}

impl Robust {
    /// Attach or clear opt-in quantile nudge and solve trust-region guards.
    ///
    /// Refused on `huber` models (which have no outside-band nudges) and on
    /// invalid guard values. Passing an all-`None` [`NudgeGuardCfg`] clears
    /// the guard with zero state overhead.
    pub fn set_nudge_guard(&mut self, cfg: NudgeGuardCfg) -> Result<(), String> {
        if !cfg.is_active() {
            self.nudge_guard = None;
            return Ok(());
        }
        let kind = self.cfg.kind();
        if !matches!(self.cfg.loss, RobustLoss::Quantile { .. }) {
            return Err(format!(
                "{kind}: quantile nudge guards apply only to quantile, not {kind}. \
                 Leave them out, or fit with quantile."
            ));
        }
        cfg.validate(kind)?;
        let n = self.cfg.n_targets;
        let k = self.cfg.k_total();
        self.nudge_guard = Some(Box::new(NudgeGuard::new(cfg, n, k)));
        Ok(())
    }

    /// The configured quantile nudge guards, or `None` when all are off.
    pub fn nudge_guard(&self) -> Option<NudgeGuardCfg> {
        self.nudge_guard.as_ref().map(|g| g.cfg)
    }

    /// Validate restored guard state shapes and finiteness (`Robust::restore`).
    pub(super) fn validate_nudge_guard(&self) -> Result<(), StateError> {
        let Some(g) = self.nudge_guard.as_deref() else {
            return Ok(());
        };
        let kind = self.cfg.kind();
        if !matches!(self.cfg.loss, RobustLoss::Quantile { .. }) || !g.cfg.is_active() {
            return Err(StateError::Invalid(format!(
                "{kind}: it is damaged, since its saved nudge guard does not match its loss. \
                 Load an undamaged copy of the state file, or rebuild it from its input."
            )));
        }
        crate::model::check_cfg(kind, g.cfg.validate(kind))?;
        let (n, k) = (self.cfg.n_targets, self.cfg.k_total());
        let df_ok = if g.cfg.nudge_leverage_cap.is_some() {
            g.df_eff.len() == n && g.df_eff.iter().all(|v| v.is_finite() && *v >= 0.0)
        } else {
            g.df_eff.is_empty()
        };
        let budget_ok = if g.cfg.nudge_budget_scale.is_some() {
            g.nudge_y.len() == n
                && g.nudge_y.iter().all(|v| v.is_finite())
                && g.nudge_c.len() == n
                && g.nudge_c
                    .iter()
                    .all(|v| v.len() == k && v.iter().all(|x| x.is_finite()))
        } else {
            g.nudge_y.is_empty() && g.nudge_c.is_empty()
        };
        let ib_ok = if g.cfg.band_collapse_floor.is_some() {
            g.ib_ratio.len() == n && g.ib_ratio.iter().all(|v| v.is_finite() && *v >= 0.0)
        } else {
            g.ib_ratio.is_empty()
        };
        if !(df_ok && budget_ok && ib_ok) {
            return Err(StateError::Invalid(format!(
                "{kind}: it is damaged, since its saved nudge guard state does not match its \
                 features and targets. Load an undamaged copy of the state file, or rebuild it \
                 from its input."
            )));
        }
        Ok(())
    }

    /// Reset per-target transient guard accumulators when history is forgotten
    /// or replayed by a refit.
    pub(super) fn guard_on_forget(&mut self, j: usize) {
        let Some(g) = self.nudge_guard.as_deref_mut() else {
            return;
        };
        if let Some(ny) = g.nudge_y.get_mut(j) {
            *ny = 0.0;
        }
        if let Some(nc) = g.nudge_c.get_mut(j) {
            nc.fill(0.0);
        }
        if let Some(ib) = g.ib_ratio.get_mut(j) {
            *ib = 1.0;
        }
    }

    /// Clear cumulative nudge entries for still features whose cross-moments
    /// were zeroed by [`Self::clear_still_features`].
    pub(super) fn guard_clear_still_feature(&mut self, j: usize, i: usize) {
        if let Some(g) = self.nudge_guard.as_deref_mut()
            && let Some(nc) = g.nudge_c.get_mut(j)
            && let Some(v) = nc.get_mut(i)
        {
            *v = 0.0;
        }
    }

    /// Scale cumulative inter-solve nudges by `a = aged / (aged + w)` when an
    /// in-band `Fit` row blends the mean-form accumulators.
    #[inline]
    pub(super) fn guard_scale_nudges(&mut self, j: usize, a: f64) {
        let Some(g) = self.nudge_guard.as_deref_mut() else {
            return;
        };
        if let Some(ny) = g.nudge_y.get_mut(j) {
            *ny *= a;
        }
        if let Some(nc) = g.nudge_c.get_mut(j) {
            for v in nc.iter_mut() {
                *v *= a;
            }
        }
    }

    /// Record an in-band Newton-phase hit in `ib_ratio[j]`.
    pub(super) fn guard_note_in_band(&mut self, j: usize, weight: f64, band: Option<Drawn>) {
        let Some(drawn) = band else {
            return;
        };
        let RobustLoss::Quantile { tau } = self.cfg.loss else {
            return;
        };
        if self
            .nudge_guard
            .as_deref()
            .and_then(|g| g.cfg.band_collapse_floor)
            .is_none()
        {
            return;
        }
        let w_rel = weight / self.sum_unit(j);
        if !(w_rel > 0.0 && w_rel.is_finite()) {
            return;
        }
        let p_exp = expected_band_prob(tau, drawn.width);
        let u = (w_rel * p_exp) / COLLAPSE_EXPECTED_HITS;
        let gamma = 1.0 / (1.0 + u);
        if let Some(g) = self.nudge_guard.as_deref_mut()
            && let Some(ib) = g.ib_ratio.get_mut(j)
        {
            *ib = gamma * *ib + (1.0 - gamma) * (1.0 / p_exp);
        }
    }

    /// Record an outside-band Newton-phase miss in `ib_ratio[j]` and, when
    /// `ib_ratio[j] < band_collapse_floor`, return Huber-weighted LS recovery
    /// weights `(w_fit, w_band)` so curvature recovers instead of starving.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn guard_check_band_collapse(
        &mut self,
        j: usize,
        yj: f64,
        pj: f64,
        scale: Option<f64>,
        weight: f64,
        band: Option<Drawn>,
        movement: f64,
    ) -> Option<(f64, f64)> {
        let drawn = band?;
        let scale = scale?;
        let RobustLoss::Quantile { tau } = self.cfg.loss else {
            return None;
        };
        let floor = self.nudge_guard.as_deref()?.cfg.band_collapse_floor?;
        let w_rel = weight / self.sum_unit(j);
        if !(w_rel > 0.0 && w_rel.is_finite()) {
            return None;
        }
        let p_exp = expected_band_prob(tau, drawn.width);
        let u = (w_rel * p_exp) / COLLAPSE_EXPECTED_HITS;
        let gamma = 1.0 / (1.0 + u);
        let (collapsed, c_h, df_eff) = {
            let g = self.nudge_guard.as_deref_mut()?;
            let ib = g.ib_ratio.get_mut(j)?;
            *ib *= gamma;
            let df = g.df_eff.get(j).copied().unwrap_or(1.0);
            (*ib < floor, g.cfg.nudge_leverage_cap, df)
        };
        if !collapsed {
            return None;
        }
        let abs_r = (yj - pj).abs();
        let cut = COLLAPSE_HUBER_DELTA * scale;
        let w_rob = if abs_r <= cut || abs_r == 0.0 {
            1.0
        } else {
            cut / abs_r
        };
        let w_x = match c_h {
            Some(c_h) => mallows_weight(c_h, df_eff, movement, self.cfg.fit_intercept),
            None => 1.0,
        };
        let w_rec = weight * w_rob * w_x;
        if w_rec > 0.0 && w_rec.is_finite() {
            Some((w_rec, w_rec))
        } else {
            None
        }
    }

    /// Apply outside-band Mallows Mahalanobis leverage capping to `nudge`.
    #[inline]
    pub(super) fn guard_cap_nudge_leverage(&self, j: usize, nudge: f64, movement: f64) -> f64 {
        let Some(g) = self.nudge_guard.as_deref() else {
            return nudge;
        };
        let Some(c_h) = g.cfg.nudge_leverage_cap else {
            return nudge;
        };
        let df = g.df_eff.get(j).copied().unwrap_or(1.0);
        nudge * mallows_weight(c_h, df, movement, self.cfg.fit_intercept)
    }

    /// Apply a row's outside-band nudge `(step, step * dev)` subject to the
    /// cumulative inter-solve budget `||n_cum||_{A^-1} <= c_budget * scale`.
    pub(super) fn guard_apply_budgeted_nudge(&mut self, j: usize, step: f64, scale: Option<f64>) {
        let Some(c_budget) = self
            .nudge_guard
            .as_deref()
            .and_then(|g| g.cfg.nudge_budget_scale)
        else {
            return;
        };
        let Some(scale) = scale else {
            return;
        };
        let k = self.cfg.k_total();
        let intercept = self.cfg.fit_intercept;
        let (ny_prev, mut nc_prev) = {
            let g = self
                .nudge_guard
                .as_deref_mut()
                .expect("guard checked above");
            let ny = g.nudge_y[j];
            let nc = std::mem::take(&mut g.nudge_c[j]);
            (ny, nc)
        };
        let ny_cand = ny_prev + step;
        let cov = &self.cov[j];
        // Build candidate cumulative nudge in `self.scratch.inv_s` (reused buffer
        // of length `k`, zero allocations after first row).
        let nc_cand = &mut self.scratch.inv_s;
        nc_cand.clear();
        for i in 0..k {
            nc_cand.push(nc_prev[i] + step * cov.deviation(i, self.zbuf[i]));
        }

        // Exact band-Gram A^{-1} norm of `(ny_cand, nc_cand)`.
        let shift_sq = if let Some(sys) = self.systems.0.get(j).and_then(Option::as_ref) {
            let u = &mut self.nudge.u;
            u.clear();
            if intercept {
                for &i in &sys.keep {
                    u.push(nc_cand[i + 1] / sys.s[i]);
                }
            } else {
                for &i in &sys.keep {
                    u.push((nc_cand[i] + cov.mean(i) * ny_cand) / sys.s[i]);
                }
            }
            let q = match &sys.factor {
                Some(f) => f.quad_form(u, &mut self.nudge.work),
                None => 0.0,
            };
            if q.is_nan() {
                f64::INFINITY
            } else if intercept {
                ny_cand * ny_cand + q.max(0.0)
            } else {
                q.max(0.0)
            }
        } else if intercept {
            ny_cand * ny_cand
        } else {
            0.0
        };

        let budget = c_budget * scale;
        let (ny_new, alpha) = if !shift_sq.is_finite() {
            // Non-finite norm: reject this row's contribution cleanly.
            let g = self.nudge_guard.as_deref_mut().expect("guard checked");
            g.nudge_c[j] = nc_prev;
            return;
        } else {
            let shift_norm = shift_sq.sqrt();
            if shift_norm > budget && shift_norm > 0.0 {
                let a = budget / shift_norm;
                (a * ny_cand, Some(a))
            } else {
                (ny_cand, None)
            }
        };

        if let Some(a) = alpha {
            let dy = ny_new - ny_prev;
            for (i, ci) in self.cross[j].iter_mut().enumerate() {
                let nc_i = a * nc_cand[i];
                *ci += nc_i - nc_prev[i];
                nc_prev[i] = nc_i;
            }
            if dy != 0.0 {
                crate::comp::add(&mut self.ybar[j], &mut self.ybar_lo[j], dy);
            }
        } else {
            for (i, (ci, &zi)) in self.cross[j].iter_mut().zip(self.zbuf.iter()).enumerate() {
                *ci += step * cov.deviation(i, zi);
                nc_prev[i] = nc_cand[i];
            }
            if step != 0.0 {
                crate::comp::add(&mut self.ybar[j], &mut self.ybar_lo[j], step);
            }
        }

        let g = self.nudge_guard.as_deref_mut().expect("guard checked");
        g.nudge_y[j] = ny_new;
        g.nudge_c[j] = nc_prev;
    }

    /// Enforce Gram-metric trust-region step clamp at an online solve and
    /// re-anchor `cross[j]` and `ybar[j]` when damped.
    pub(super) fn guard_clamp_solve_step(
        &mut self,
        sc: &mut SolveScratch,
        j: usize,
        prev_beta: &[f64],
        out: &mut [f64],
        jitter: f64,
    ) {
        let Some(c_step) = self
            .nudge_guard
            .as_deref()
            .and_then(|g| g.cfg.max_solve_step_scale)
        else {
            return;
        };
        let Some(scale) = self.residual_scale(j) else {
            return;
        };
        let max_move = c_step * scale;
        if !(max_move.is_finite() && max_move > 0.0) {
            return;
        }
        let kk = sc.keep.len();
        let intercept = self.cfg.fit_intercept;
        let off = usize::from(intercept);

        // Compute `delta_sol[p] = (out[keep[p] + off] - prev_beta[keep[p] + off]) * s[keep[p]]`.
        let delta = &mut sc.inv_s;
        delta.clear();
        for &i in &sc.keep {
            delta.push((out[i + off] - prev_beta[i + off]) * sc.s[i]);
        }
        let mut move_a_sq = 0.0;
        for p in 0..kk {
            let dp = delta[p];
            let diag = sc.a[p * kk + p] + jitter;
            move_a_sq += dp * diag * dp;
            for q in 0..p {
                move_a_sq += 2.0 * dp * sc.a[p * kk + q] * delta[q];
            }
        }
        let cov = &self.cov[j];
        let (prev_yhat_mu, dy_mu) = if intercept {
            let kf = self.cfg.n_features;
            let mut prev_mu = prev_beta[0];
            for i in 0..kf {
                prev_mu += cov.mean(i + 1) * prev_beta[i + 1];
            }
            (prev_mu, self.ybar[j] - prev_mu)
        } else {
            (0.0, 0.0)
        };
        let tot_sq = move_a_sq.max(0.0) + dy_mu * dy_mu;
        if !tot_sq.is_finite() {
            return;
        }
        let tot_move = tot_sq.sqrt();
        if tot_move <= max_move || tot_move == 0.0 {
            return;
        }
        let alpha = max_move / tot_move;

        // Overwrite `delta` with damped standardized solution `sol_new`.
        for (p, &i) in sc.keep.iter().enumerate() {
            let sol_new = prev_beta[i + off] * sc.s[i] + alpha * delta[p];
            delta[p] = sol_new;
            out[i + off] = sol_new / sc.s[i];
        }
        if intercept {
            let ybar_new = prev_yhat_mu + alpha * dy_mu;
            self.ybar[j] = ybar_new;
            self.ybar_lo[j] = 0.0;
            let mut b0 = ybar_new;
            for i in 0..self.cfg.n_features {
                b0 -= cov.mean(i + 1) * out[i + 1];
            }
            out[0] = b0;
        }
        // Re-anchor `cross[j]` on kept columns to `A_reg * sol_new` so damped
        // nudges do not persist into subsequent solves.
        for p in 0..kk {
            let mut c_std = (sc.a[p * kk + p] + jitter) * delta[p];
            for (q, &sq) in delta.iter().enumerate().take(p) {
                c_std += sc.a[p * kk + q] * sq;
            }
            for (q, &sq) in delta.iter().enumerate().skip(p + 1) {
                c_std += sc.a[q * kk + p] * sq;
            }
            let i = sc.keep[p];
            if intercept {
                self.cross[j][i + 1] = c_std * sc.s[i];
            } else {
                self.cross[j][i] = c_std * sc.s[i] - cov.mean(i) * self.ybar[j];
            }
        }
    }

    /// Combined post-solve hook: enforces optional Gram-metric trust-region
    /// clamping on online solves, then refreshes `df_eff[j]` and resets
    /// inter-solve nudge accumulators.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn guard_finish_solve(
        &mut self,
        sc: &mut SolveScratch,
        j: usize,
        clamp_step: bool,
        prev_beta: Option<&[f64]>,
        out: &mut [f64],
        solved: Option<(&crate::SpdFactor, f64)>,
    ) {
        if clamp_step
            && self
                .nudge_guard
                .as_ref()
                .is_some_and(|g| g.has_step_clamp())
            && let Some(prev) = prev_beta
        {
            let jitter = solved.map_or(0.0, |(f, _)| f.jitter());
            self.guard_clamp_solve_step(sc, j, prev, out, jitter);
        }
        self.guard_after_solve(j, solved);
    }

    /// Update `df_eff[j]` and clear inter-solve nudge accumulators after a
    /// successful solve of target `j`.
    pub(super) fn guard_after_solve(&mut self, j: usize, solved: Option<(&crate::SpdFactor, f64)>) {
        let Some(g) = self.nudge_guard.as_deref_mut() else {
            return;
        };
        if let Some(df_slot) = g.df_eff.get_mut(j) {
            *df_slot = match solved {
                Some((f, lam)) => {
                    let inv = f.inverse_diagonal(f.order());
                    let df: f64 = inv
                        .into_iter()
                        .map(|d| (1.0 - lam * d).clamp(0.0, 1.0))
                        .sum();
                    if df.is_finite() { df } else { 1.0 }
                }
                None => 1.0,
            };
        }
        if let Some(ny) = g.nudge_y.get_mut(j) {
            *ny = 0.0;
        }
        if let Some(nc) = g.nudge_c.get_mut(j) {
            nc.fill(0.0);
        }
    }
}
