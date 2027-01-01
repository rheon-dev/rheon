//! Huber-specialized `step_row_into` path, free of quantile-only branches
//! (servings, residual levels, bands, nudges, Kish squares, and band systems).

use super::{RefitBuf, Robust, RowBuf, features_learn};
use crate::Step;

impl Robust {
    /// Huber-only specialization of `OnlineModel::step_row_into`, bit-identical
    /// to the general step with all quantile-only branches stripped.
    pub(super) fn step_row_huber(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        delta: f64,
        out: &mut Step,
    ) {
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            self.row_age.take();
            *out = refused;
            return;
        }
        let late = self.row_age.take();
        let m = self.cfg.n_targets;
        let k = self.cfg.k_total();
        let decay = self.cfg.decay;
        let lam = self.decay_cache.get_or(d_clock, |d| decay.factor(d));
        let lam_scale = match self.cfg.huber_scale_decay {
            Some(d) => self.scale_decay_cache.get_or(d_clock, |dt| d.factor(dt)),
            None => lam,
        };

        let (nc, weighing) = (self.cfg.n_sets(), self.cfg.weighing_set());
        let floor = self.cfg.floor_at(weighing);

        // ---- predict (state before the update) ----
        let any_withheld = self.predict_at_into(x, floor, out);
        let own = (!self.cfg.min_weight_holds_learning && any_withheld)
            .then(|| self.slot_predictions(x, floor));
        let pred = own.as_deref().unwrap_or(&out.pred);

        let emit = self.cfg.emit_scale;
        let mut seen = if emit {
            match out.extra.take() {
                Some(crate::Extra::Huber { mut scale }) => {
                    scale.clear();
                    scale.resize(m, f64::NAN);
                    scale
                }
                _ => vec![f64::NAN; m],
            }
        } else {
            out.extra = None;
            Vec::new()
        };

        // Under a span refit, check the whole row's buffer growth atomically
        // before moving any clock, weight, moment, or target buffer.
        if self.over.is_some() {
            self.since_solve.discard_next();
            if let Some(p) = &mut self.place {
                p.discard_next();
            }
            if emit {
                for (j, s) in seen.iter_mut().enumerate() {
                    *s = self.scale_after_age(j, lam_scale).unwrap_or(f64::NAN);
                }
                out.extra = Some(crate::Extra::Huber { scale: seen });
            }
            return;
        }
        if self.cfg.refit_clock.is_some() && self.refit.iter().any(RefitBuf::open) {
            let delta_bytes = self.span_row_delta(x, y, pred, nc, weighing, weight, lam, lam_scale);
            if delta_bytes > 0 {
                let held: u64 = self.refit.iter().map(RefitBuf::held_bytes).sum();
                let limit = self.span_cap();
                let mut guard = crate::clock_span::HeldCap {
                    over: &mut self.over,
                    warned: &mut self.warned,
                    warning: &mut self.warning,
                };
                if !guard.admit(held + delta_bytes, limit) {
                    self.since_solve.discard_next();
                    if let Some(p) = &mut self.place {
                        p.discard_next();
                    }
                    if emit {
                        for (j, s) in seen.iter_mut().enumerate() {
                            *s = self.scale_after_age(j, lam_scale).unwrap_or(f64::NAN);
                        }
                        out.extra = Some(crate::Extra::Huber { scale: seen });
                    }
                    return;
                }
                guard.note(held + delta_bytes, limit);
            }
        }

        if self.zbuf.len() != k {
            self.zbuf = RowBuf(vec![0.0; k]);
        }
        if self.cfg.fit_intercept {
            self.zbuf[0] = 1.0;
            self.zbuf[1..].copy_from_slice(x);
        } else {
            self.zbuf.copy_from_slice(x);
        }

        // ---- solve schedule ----
        self.w_raw = lam * self.w_raw + weight;
        self.since_solve.step(d_clock);
        let now = self.place.as_mut().map(|p| p.step(d_clock));
        let teaches = weight > 0.0;
        if teaches {
            self.rows_since_solve += 1;
            self.weight_since_solve += weight;
        }
        let explicit = self.cfg.solve_share.is_none()
            && (crate::since::clock_due(&self.since_solve, self.cfg.solve_every)
                || self.rows_since_solve >= self.cfg.max_rows_between_solves);
        let first = self.first_period_by_share && self.cfg.solve_share.is_none();
        let by_share = |share: f64| self.weight_since_solve >= share * self.w_raw;
        let by_cadence = teaches
            && match self.cfg.solve_share {
                Some(share) => by_share(share),
                None => explicit || (first && by_share(crate::DEFAULT_SOLVE_SHARE)),
            };
        let due = teaches
            && (by_cadence
                || self.rows_since_solve >= self.cfg.max_rows_between_solves
                || (self.beta.is_none() && self.w_raw >= self.cfg.first_solve_at())
                || (0..m).any(|j| self.own_solve(j, y[j].is_some(), lam, weight, floor)));

        // ---- per-target Huber IRLS update ----
        let mut refits: Vec<usize> = Vec::new();
        for j in 0..m {
            self.wsig[j] *= lam_scale;
            if let Some(q) = self.mad.get_mut(j) {
                q.age(lam_scale);
            }
            if emit {
                seen[j] = self.residual_scale(j).unwrap_or(f64::NAN);
            }
            let present = lam * self.wobs[j];
            let rows = lam * self.nobs[j];
            let Some(yj) = y[j] else {
                if self.age_refit(j, lam, lam_scale, now) {
                    refits.push(j);
                }
                self.cov[j].decay(lam);
                let gram = (&self.cov[j], usize::from(self.cfg.fit_intercept));
                features_learn(
                    &mut self.spread,
                    &mut self.level,
                    j,
                    (x, lam, 0.0, 0.0),
                    gram,
                );
                self.wj[j] *= lam;
                self.wobs[j] = present;
                self.nobs[j] = rows;
                continue;
            };
            let lam_t = if self.cfg.min_weight_holds_learning {
                lam
            } else {
                crate::gaps::decay_into(lam, self.wobs[j], weight)
            };
            let (present, rows) = (lam_t * self.wobs[j], lam_t * self.nobs[j]);
            self.wobs[j] = present + if teaches { weight } else { 0.0 };
            let spread_w = if teaches { weight } else { 0.0 };
            let row = crate::own_size::aged(1.0, late);
            self.nobs[j] = rows + if teaches { row } else { 0.0 };
            if let Some(n) = self.seen.get_mut(j)
                && teaches
            {
                if present == 0.0 {
                    *n = 0;
                }
                if *n < floor {
                    *n += 1;
                }
            }
            let scale = self.residual_scale(j);
            let aged = lam_t * self.wj[j];
            let pj = pred[j * nc + weighing];
            let e_abs = if pj.is_finite() {
                (yj - pj).abs()
            } else {
                f64::NAN
            };
            let w = self.huber_row_weight(yj, pj, scale, weight, delta);
            if !w.is_finite() || w <= 0.0 {
                self.flush_spread_scale_target(j);
                let row = (x, lam_t, spread_w, self.scale_weight(spread_w, 0.0));
                let gram = (&self.cov[j], usize::from(self.cfg.fit_intercept));
                let _ = features_learn(&mut self.spread, &mut self.level, j, row, gram);
                self.cov[j].decay(lam_t);
                self.wj[j] = aged;
                if teaches && !w.is_nan() {
                    if self.buffer_row(j, x, yj, e_abs, weight, lam, lam_scale, now) {
                        refits.push(j);
                    }
                } else {
                    if self.age_refit(j, lam, lam_scale, now) {
                        refits.push(j);
                    }
                    continue;
                }
            } else {
                let row = (x, lam_t, spread_w, self.scale_weight(spread_w, w));
                let gram = (&self.cov[j], usize::from(self.cfg.fit_intercept));
                let _ = features_learn(&mut self.spread, &mut self.level, j, row, gram);
                let wj_new = aged + w;
                let a = aged / wj_new;
                let bb = w / wj_new;
                let dy = crate::comp::dev(yj, self.ybar[j], self.ybar_lo[j]);
                let ab_dy = a * bb * dy;
                let cov = &self.cov[j];
                for (i, (ci, &zi)) in self.cross[j].iter_mut().zip(self.zbuf.iter()).enumerate() {
                    *ci = a * *ci + ab_dy * cov.deviation(i, zi);
                }
                crate::comp::step_toward(&mut self.ybar[j], &mut self.ybar_lo[j], yj, dy, a, bb);
                self.cov[j].update(&self.zbuf, lam_t, w);
                self.wj[j] = wj_new;
                self.mark_spread_scale_dirty(j);
                if self.buffer_row(j, x, yj, e_abs, weight, lam, lam_scale, now) {
                    refits.push(j);
                }
            }
            if pj.is_finite() {
                let resid = yj - pj;
                let ws_new = self.wsig[j] + weight;
                let s2 = (self.wsig[j] * self.sig2[j] + weight * resid * resid) / ws_new;
                if s2.is_finite() {
                    self.sig2[j] = s2;
                    self.wsig[j] = ws_new;
                }
                if !self.refit.get(j).is_some_and(RefitBuf::reads_resid) && j < self.mad.len() {
                    let e = self.resolved(j, resid).abs();
                    self.mad[j].add(e, weight);
                }
            }
        }

        if due {
            let period = crate::since::FirstPeriod::keep(
                first && !explicit,
                &self.since_solve,
                self.rows_since_solve,
            );
            self.solve();
            self.first_period_by_share &= !(first && explicit);
            period.put_back(&mut self.since_solve, &mut self.rows_since_solve);
        }
        for &j in &refits {
            self.refit_target(j);
        }
        out.extra = emit.then_some(crate::Extra::Huber { scale: seen });
    }
}
