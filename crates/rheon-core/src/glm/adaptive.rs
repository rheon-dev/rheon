//! `glm`'s adaptive refit: its checks, the replay and the slide (docs/PLAN.md
//! task 815), out of `glm.rs` for its size.
//!
//! The recursion
//! freezes each row's curvature and working response at the fit that
//! scored it, `η_i⁻ = x̃_i'β_{i−1}` (for a row of a committed buffer, the
//! commit's fit), so `β_n` solves the score equations with each row's score
//! replaced by its tangent there, and the batch fit `b̂` the score equations
//! themselves:
//!
//! ```text
//! Σ_i x̃_i [s_i(η_i⁻) − W_i⁻ (x̃_i'β_n − η_i⁻)] = 0       s_i the row's score in η
//! Σ_i x̃_i s_i(x̃_i'b̂) = 0
//! ```
//!
//! Their difference, without penalty, decay or the second-order term, is an
//! identity:
//!
//! ```text
//! G_n (β_n − b̂) = Σ_i x̃_i r_i,       r_i = s_i(η_i⁻) − s_i(η̂_i) − W_i⁻ (η̂_i − η_i⁻)
//! Poisson, log link:  r_i = μ_i⁻ (e^(d_i) − 1 − d_i),      d_i = x̃_i'(b̂ − β_{i−1})
//! ```
//!
//! Under the log link every term is at least 0 (`e^d ≥ 1 + d`), so nothing
//! a later row does cancels an earlier row's remainder: later rows only add
//! to `G_n`, the gap lasts, and it falls as `1/n` in the coefficient and as
//! `1/√n` in standard errors. Where the rows come in an order that tells
//! nothing of their targets, `d_i` is the fit's own sampling error, `E[W d²]
//! ≈ k/i`, the sum grows as `(k/2) ln(n/n₀)` and the gap is the
//! second-order term's, which the term above removes. Where the order tells
//! of the target -- a piece of survival time that ends in an event known
//! before the same piece of a survivor, a label that comes later for one
//! outcome than for the other -- the batch fit of the rows so far is itself
//! off by the rows at the stream's edge, `d_i` is of order 1, and each row
//! scored then keeps a remainder of order 1: on the survival stream of the
//! hazard-model how-to (entries over 50 time units, 45,799 pieces), the
//! one-pass fit ended 3.5 standard errors from statsmodels' fit of the same
//! rows on one coefficient, 0.02 on the same rows shuffled, and on a stream
//! of that kind sixteen times as long still 1.0.
//!
//! So an adaptive check commits only where the recursion would follow its
//! fit (the shared rule, [`crate::refit_rule::replay`]). At a check at `n`
//! rows the recursion has run the rows since the last check from that
//! check's installed fit, which is what a commit there would have left;
//! the check compares it, `β_rec`, with its own batch fit `b` of the same
//! rows:
//!
//! ```text
//! L² = (β_rec − b)'(G_n + P)(β_rec − b) / (u φ)     φ = 1 (Poisson, binomial, negative binomial), Pearson's dispersion otherwise
//! ```
//!
//! (`u` the weights' own size, *The gate*), the largest gap over every
//! direction in the batch fit's own standard errors, and commits only where
//! `L ≤ 1/4`, the library's line for a determined `η`
//! ([`crate::refit_rule::REPLAY_CUT`]). The first check has no last check
//! and does not commit. It reads no new state and runs no extra fit: a
//! quadratic form a check. It reads the damage a commit would do rather
//! than whether the rows are exchangeable, so it stays quiet on rows that
//! are dependent but tell nothing of their targets (Poisson rows with
//! AR(1) features at 0.95 read at most 0.04 at every doubling) and waits
//! longer on rows noisier than the family says, where the recursion lags
//! more. Its cost on an ordinary stream is its first checks: a commit
//! moves one or two doublings later. It reads the last doubling, not the
//! next: a stream that turns after its commit is not caught. At the decay's
//! plateau ([`crate::refit_rule::plateaued`]) it holds nothing back: the
//! recursion since the last check has all but forgotten that check's fit,
//! so its replay reads the recursion's own lag, which no later commit
//! changes ([`crate::refit_rule`], *The replay*).
//!
//! **The slide.** A buffer that fills the room with its replay not passed
//! is not committed whatever its rows say, as it once was: its oldest
//! quarter of the room ([`crate::refit_rule::slide_block`]) is frozen at the
//! check's fit `b_z`, each row's Fisher weight `c` and score `s` there
//! summed into
//!
//! ```text
//! G_f = Σ c x̃x̃',    h_f = Σ (c x̃x̃'b_z + v s x̃)
//! ```
//!
//! and freed, and every later fit of the buffer minimises the rows held
//! beside the quadratic `½ b'G_f b − h_f'b` that stands for the frozen ones
//! (decayed as their weights are). Each check at a doubling of the learned
//! rows reads its replay as before, the recursion running from the last
//! doubling's fit; the one that passes commits with `G = G_f + Σ c x̃x̃'`
//! over the rows held and frees both. A row is then frozen at a batch fit
//! of the rows of a room around it, rather than at the fit before it, and
//! at a fit that does not inherit the recursion's own lag. A target that
//! reaches the room with its replay not passed is said once by the bank
//! and counted in `summary()`'s `refit_at_room`. Under the inverse and
//! power links the room commits instead: their deviance is far from a
//! quadratic away from the fit it was read at (one Gamma row a million
//! times the rest, under the inverse link, left a slid fit 0.7 from the
//! batch fit's), so the frozen rows would not stand for themselves; the
//! notice and the count are the same. The frozen sums cost
//! `8 (k(k+1)/2 + k)` bytes a target beside the room, and the room is held
//! until the replay passes: on a stream whose batch fit never settles (a
//! coefficient drifting with no decay asked), for the stream's life, and
//! there a `half_life`, whose decayed fit the recursion follows, is the
//! remedy. While it slides, a refit of the rows held each quarter of the
//! room (the CHANGELOG's Performance entry gives both costs measured).
//!

use super::*;

/// A sliding buffer's frozen rows (the module docs): their information `G_f`, packed lower, and `h_f`, which stand
/// for their deviance as the quadratic `½ b'G_f b − h_f'b` beside the rows
/// held, its gradient `G_f b − h_f`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Frozen<'a> {
    pub(super) gram: &'a [f64],
    pub(super) score: &'a [f64],
}

impl Frozen<'_> {
    /// `½ b'G_f b − h_f'b`.
    pub(super) fn value(&self, b: &[f64]) -> f64 {
        0.5 * quad_packed(self.gram, b) - self.score.iter().zip(b).map(|(h, v)| h * v).sum::<f64>()
    }

    /// `(h_f − G_f b)'d`: the frozen rows' score at `b` along `d`.
    pub(super) fn score_along(&self, b: &[f64], d: &[f64]) -> f64 {
        let mut s = 0.0;
        for (i, (h, di)) in self.score.iter().zip(d).enumerate() {
            s += (h - self.gram_row(i, b)) * di;
        }
        s
    }

    /// `(G_f b)_i`, from the packed lower triangle.
    pub(super) fn gram_row(&self, i: usize, b: &[f64]) -> f64 {
        b.iter()
            .enumerate()
            .map(|(m, bm)| self.gram[if m <= i { at(i, m) } else { at(m, i) }] * bm)
            .sum()
    }
}

impl Glm {
    /// An adaptive try at a doubling of the learned rows (the module docs):
    /// whether it committed. A try that does not commit installs its fit
    /// where the rows determine it, so the rows until the next try are the
    /// recursion's from it, which the next try's replay reads.
    pub(super) fn adaptive_check(
        &mut self,
        j: usize,
        cfg_r: &GlmCfg,
        fit: Option<&(Vec<f64>, u32, bool)>,
        plateau_kept: bool,
    ) -> (bool, f64) {
        let nf = self.cfg.n_features;
        let k = self.cfg.k_total();
        // Every check starts the plateau's count again.
        let r = &mut self.refit[j];
        let had_check = r.tried > 0;
        r.tried = r.learned;
        r.kept = 1.0;
        r.kept_mid = 1.0;
        r.replayed = false;
        let Some((b, passes, true)) = fit else {
            return (false, f64::INFINITY);
        };
        let (b, passes) = (b.clone(), *passes);
        if self.refit[j].frozen > 0 {
            return self.sliding_check(j, cfg_r, b, passes, had_check, had_check && plateau_kept);
        }
        // Build Gram at `b` and evaluate row leverages via its Cholesky
        // factor in O(n k² / 2) with zero sorting or heap allocation.
        let fam = self.cfg.family();
        let off = usize::from(self.cfg.fit_intercept);
        let decay = self.refit[j].decay;
        let pen = buffer_penalties_at(cfg_r, &self.refit[j].rows, nf, decay);
        let unit = self.weight_unit(j);
        let mut g = vec![0.0; k * (k + 1) / 2];
        let (mut w_sum, mut w2_sum) = (0.0_f64, 0.0_f64);
        // Pearson's sum, `Σ v (y − μ)²/V(μ)`, and whether a row sits on
        // the link's clip, where the fit has not found its mean.
        let (mut pearson, mut clipped) = (0.0_f64, false);
        // The deviance's sum, `Σ v d(y, μ)`, where the gate reads it.
        let (tracked, mut deviance) = (self.tracks_dispersion(), 0.0_f64);
        let rows = &self.refit[j].rows;
        let n_rows = rows.len() / (self.cfg.buffer_width());
        let x = &mut self.work.x;
        for row in rows.chunks_exact(self.cfg.buffer_width()) {
            let v = row[nf + 1] * decay;
            w_sum += v;
            w2_sum += v * v;
            x[off..].copy_from_slice(&row[..nf]);
            let eta = self.cfg.eta_buffered(&b, row);
            let Some(wk) = fam.working(eta, row[nf]) else {
                continue;
            };
            if wk.eta != eta || at_clip(&fam, wk.eta) {
                clipped |= v > 0.0;
                continue;
            }
            let r = row[nf] - wk.mu;
            pearson += v * r * r / fam.variance(wk.mu);
            if tracked {
                deviance += v * fam.unit_deviance(row[nf], wk.mu);
            }
            let c = v * wk.w;
            for i in 0..k {
                for m in 0..=i {
                    g[at(i, m)] += c * x[i] * x[m];
                }
            }
        }
        if !factor_ridged(&g, &pen, k, &mut self.work.l) {
            return (false, f64::INFINITY);
        }
        let l = &self.work.l;
        let u = &mut self.work.d;
        // How much of its coefficient each penalty's pseudo-row holds:
        // where the penalty, not the rows, holds the fit, every row's
        // leverage is small for that reason alone.
        let share = ridge_share(&g, l, &pen, k, u);
        u.resize(k, 0.0);
        let (mut h_max, mut edf, mut hi_count) = (0.0_f64, 0.0_f64, 0usize);
        // The largest `x̃'(G + P)⁻¹x̃` over the rows, and over the bulk's.
        let (mut q_max, mut q_bulk) = (0.0_f64, 0.0_f64);
        // The information of the rows at or under half the cut.
        let mut g_bulk = vec![0.0; k * (k + 1) / 2];
        // Under the inverse and power links, the row whose deletion
        // moves the fit furthest in the information norm, `D = (v s)²
        // q/(1 − h)²` (Cook's distance without its dispersion): its
        // index and `v s/(1 − h)`, the one-step deletion's multiplier
        // (`ownership`). A leverage of 1 is owned outright.
        let influence = !fam.link.defined_at_zero();
        let (mut d_max, mut top) = (0.0_f64, None);
        for (i_row, row) in rows.chunks_exact(self.cfg.buffer_width()).enumerate() {
            let v = row[nf + 1] * decay;
            x[off..].copy_from_slice(&row[..nf]);
            let eta = self.cfg.eta_buffered(&b, row);
            let Some(wk) = fam.working(eta, row[nf]) else {
                continue;
            };
            if wk.eta != eta {
                continue;
            }
            let c = v * wk.w;
            if c <= 0.0 {
                continue;
            }
            for i in 0..k {
                let mut s = x[i];
                for m in 0..i {
                    s -= l[at(i, m)] * u[m];
                }
                u[i] = s / l[at(i, i)];
            }
            let quad: f64 = u.iter().map(|t| t * t).sum();
            let h = (c * quad).min(1.0);
            if h > h_max {
                h_max = h;
            }
            if influence {
                // At `h = 1` the pull is not finite, and nor is the
                // deletion's move: the row owns the fit.
                let pull = v * wk.score / (1.0 - h);
                let d_i = if h >= 1.0 {
                    f64::INFINITY
                } else {
                    pull * pull * quad
                };
                if d_i > d_max {
                    d_max = d_i;
                    top = Some((i_row, pull));
                }
            }
            q_max = q_max.max(quad);
            edf += h;
            if h > 0.5 * ADAPTIVE_H_CUT {
                hi_count += 1;
            } else {
                q_bulk = q_bulk.max(quad);
                for i in 0..k {
                    for m in 0..=i {
                        g_bulk[at(i, m)] += c * x[i] * x[m];
                    }
                }
            }
        }
        let n_kish = if w2_sum > 0.0 {
            (w_sum * w_sum) / w2_sum
        } else {
            0.0
        };
        // Under the log and logit links `η` is in units of its own, a
        // ratio of means or of odds, so the fit is determined only where
        // its standard error at every row is at most a quarter of one:
        // `φ x̃'(G + P)⁻¹x̃ ≤ 1/16`, `φ` 1 for the Poisson and the
        // binomial and Pearson's estimate otherwise. The leverage alone
        // is relative to the row's own noise, which for a rare event is
        // vast: 16 rows of zeros, each of leverage 1/16, determine no rate.
        //
        // Both read the rows at the weights' own size `u`
        // ([`Glm::weight_unit`], 1 while every weight has been 0 or 1):
        // `G` counts each row by its weight, the scores' spread by its
        // square, so the error is `u φ q` and Pearson's degrees of
        // freedom `Σv − u edf`, neither moved by a factor on every weight.
        let phi = match fam.family {
            GlmFamily::Poisson | GlmFamily::Binomial | GlmFamily::NegativeBinomial => 1.0,
            _ if w_sum > unit * edf => pearson / (w_sum - unit * edf),
            _ => f64::INFINITY,
        };
        let precise = |q: f64| {
            !fam.link.defined_at_zero() || (!clipped && phi * (unit * q) <= ADAPTIVE_H_CUT)
        };
        let determined = share <= ADAPTIVE_H_CUT;
        let primary = determined
            && precise(q_max)
            && h_max <= ADAPTIVE_H_CUT
            && n_kish >= (1.0 / ADAPTIVE_H_CUT) * edf;
        // The bulk with no factor determines nothing alone.
        let mut l_bulk = Vec::new();
        let edf_alone = edf_of(&g_bulk, &pen, k, &mut l_bulk, u).unwrap_or(0.0);
        let bulk_settled =
            determined && precise(q_bulk) && bulk_settled(hi_count, n_rows, n_kish, edf, edf_alone);
        let decay_plateau = had_check && plateau_kept;
        // The replay (the module docs): the recursion run since the last
        // try, from that try's installed fit, against this try's batch fit,
        // in the batch fit's standard errors, `u φ (G + P)⁻¹`. The first try
        // has no last try to read it from, and does not commit. At the
        // decay's plateau it reads the recursion's own lag, which no later
        // commit changes, and holds nothing back.
        let replay = if had_check {
            crate::refit_rule::replay(&g, &pen, &self.beta[j], &b, unit * phi)
        } else {
            f64::INFINITY
        };
        #[cfg(test)]
        let replay = if self.work.replay_refused {
            f64::INFINITY
        } else {
            replay
        };
        // The replay's own reading, which the room's later try takes as
        // its own; a try held back at the plateau leaves the room to read
        // its replay (latched below, `replayed`).
        let passed = replay <= crate::refit_rule::REPLAY_CUT;
        let replayed = passed || decay_plateau;
        // The check's fit, where its own rows' bulk determines it
        // (`2 edf_alone ≥ edf`) whether or not it commits: the rows
        // that wait for the next check are the recursion's from it, not
        // from the start the buffer began at. A fit a few rows hold (a
        // Tweedie target of `2.7e-15` at `p = 3` set `|β|` to 31) is not
        // installed, and the capped recursion goes on. The commit refits
        // the buffer from its own start, so it depends on neither.
        let commit = primary || bulk_settled || decay_plateau;
        // Under the inverse and power links no commit while one row owns
        // the fit (the module docs, *A far target at the refit*): the
        // recursion after it keeps each row's curvature at the fit that
        // scored it, so a fit one row's deletion would move far is
        // handed over at a curvature that is wrong for its rows.
        let moved = match top {
            Some((i, pull)) if commit => deletion_move(cfg_r, &b, rows, l, u, i, pull),
            _ => 0.0,
        };
        let owned = moved > ADAPTIVE_H_CUT.sqrt();
        #[cfg(test)]
        self.work.checks.push(Check {
            rows: n_rows,
            commit,
            plateau: decay_plateau,
            moved,
            replay,
        });
        #[cfg(test)]
        let owned = owned && !self.work.unowned_commit;
        let positive = holds_positive(&self.cfg, &self.refit[j].rows, nf, decay);
        #[cfg(test)]
        let replayed = replayed || self.work.replay_off;
        #[cfg(test)]
        let passed = passed || self.work.replay_off;
        let settled = commit && !owned;
        let commit = settled && replayed;
        self.refit[j].replayed = passed;
        // Install the check's batch fit once its bulk determines it
        // (`edf > 0` and `2 edf_alone >= edf`, plus a positive target for
        // Tweedie), clearing any still-waiting level so the recursion
        // runs from the exact IRLS fit rather than staying blocked on an
        // intercept-only spread check.
        let was_fallback = self.refit[j].fallback;
        let installed = settled || (!clipped && edf > 0.0 && 2.0 * edf_alone >= edf && positive);
        if installed {
            self.clear_level(j);
            self.gram[j] = g;
            self.beta[j] = b;
            self.reset_rows_share(j);
            self.refit[j].cut_step = false;
            self.refit[j].fallback = false;
            if let Some(valid) = self.work.l_valid.get_mut(j) {
                *valid = false;
            }
            // While `fallback` withheld the start, dispersion took no
            // recursive rows; seed it from the clean IRLS fit so the gate
            // does not throw away the buffered rows' degrees of freedom.
            if was_fallback && !commit {
                self.seed_dispersion(j, deviance, pearson, w_sum, edf, positive);
            }
        }
        if commit {
            let r = &mut self.refit[j];
            r.free();
            r.done = true;
            r.cut_step = false;
            r.fallback = false;
            r.passes = passes;
            self.seed_dispersion(j, deviance, pearson, w_sum, edf, positive);
        }
        (commit, replay)
    }

    /// A try at a doubling while the buffer slides: the leverages were read
    /// before the room filled, and at the room only the replay and the
    /// decay's plateau decide. The try's fit, of the rows held beside the
    /// frozen rows' quadratic, is installed with `G = G_f + Σ c x̃x̃'` over
    /// the rows held at it, and commits where its replay passes or the
    /// plateau holds (`plateau`); the first try does not.
    pub(super) fn sliding_check(
        &mut self,
        j: usize,
        cfg_r: &GlmCfg,
        b: Vec<f64>,
        passes: u32,
        had_check: bool,
        plateau: bool,
    ) -> (bool, f64) {
        let nf = self.cfg.n_features;
        let (read, g, sums) = self.replay_of(j, cfg_r, &b);
        let replay = if had_check { read } else { f64::INFINITY };
        #[cfg(test)]
        let replay = if self.work.replay_refused {
            f64::INFINITY
        } else {
            replay
        };
        let (pearson, deviance, w_sum, edf) = sums;
        let commit = replay <= crate::refit_rule::REPLAY_CUT || plateau;
        #[cfg(test)]
        self.work.checks.push(Check {
            rows: self.refit[j].held() as usize,
            commit,
            plateau,
            moved: 0.0,
            replay,
        });
        let positive = holds_positive(&self.cfg, &self.refit[j].rows, nf, self.refit[j].decay);
        self.clear_level(j);
        self.gram[j] = g;
        self.beta[j] = b;
        self.reset_rows_share(j);
        self.refit[j].cut_step = false;
        self.refit[j].fallback = false;
        if let Some(valid) = self.work.l_valid.get_mut(j) {
            *valid = false;
        }
        if commit {
            let r = &mut self.refit[j];
            r.free();
            r.done = true;
            r.passes = passes;
            self.seed_dispersion(j, deviance, pearson, w_sum, edf, positive);
        }
        (commit, replay)
    }

    /// The replay of target `j`'s recursion against a try's fit `b`
    /// ([`crate::refit_rule::replay`]): `L` read at `u φ`, `φ` 1 for the
    /// Poisson, binomial and negative binomial and the rows held's Pearson
    /// dispersion otherwise; with the information `G` at `b` (the frozen
    /// rows' with the rows held), and Pearson's sum, the deviance's, the
    /// rows held's weight and the fit's `edf`.
    pub(super) fn replay_of(
        &mut self,
        j: usize,
        cfg_r: &GlmCfg,
        b: &[f64],
    ) -> (f64, Vec<f64>, (f64, f64, f64, f64)) {
        let nf = self.cfg.n_features;
        let k = self.cfg.k_total();
        let fam = self.cfg.family();
        let pen = buffer_penalties_at(cfg_r, &self.refit[j].rows, nf, self.refit[j].decay);
        let unit = self.weight_unit(j);
        let (g, pearson, deviance, w_sum) = self.held_information(j, b);
        let edf = edf_of(&g, &pen, k, &mut self.work.l, &mut self.work.d).unwrap_or(k as f64);
        let phi = match fam.family {
            GlmFamily::Poisson | GlmFamily::Binomial | GlmFamily::NegativeBinomial => 1.0,
            _ if w_sum > unit * edf => pearson / (w_sum - unit * edf),
            _ => f64::INFINITY,
        };
        let replay = crate::refit_rule::replay(&g, &pen, &self.beta[j], b, unit * phi);
        (replay, g, (pearson, deviance, w_sum, edf))
    }

    /// The information of target `j`'s rows at the fit `b`: the frozen
    /// rows' `G_f` (where the buffer slides) and `Σ v W x̃x̃'` over the rows
    /// held, packed lower; and over the rows held, Pearson's sum `Σ v (y −
    /// μ)²/V(μ)`, the deviance's `Σ v d(y, μ)` where the gate reads it, and
    /// the weight. A row the link clips gives none of them but its weight.
    pub(super) fn held_information(&mut self, j: usize, b: &[f64]) -> (Vec<f64>, f64, f64, f64) {
        let nf = self.cfg.n_features;
        let k = self.cfg.k_total();
        let fam = self.cfg.family();
        let off = usize::from(self.cfg.fit_intercept);
        let tracked = self.tracks_dispersion();
        let mut g = if self.refit[j].frozen > 0 {
            self.refit[j].frozen_gram.clone()
        } else {
            vec![0.0; k * (k + 1) / 2]
        };
        let (mut pearson, mut deviance, mut w_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
        let x = &mut self.work.x;
        let decay = self.refit[j].decay;
        for row in self.refit[j].rows.chunks_exact(self.cfg.buffer_width()) {
            let v = row[nf + 1] * decay;
            w_sum += v;
            x[off..].copy_from_slice(&row[..nf]);
            let eta = self.cfg.eta_buffered(b, row);
            let Some(wk) = fam.working(eta, row[nf]) else {
                continue;
            };
            if wk.eta != eta {
                continue;
            }
            let r = row[nf] - wk.mu;
            pearson += v * r * r / fam.variance(wk.mu);
            if tracked {
                deviance += v * fam.unit_deviance(row[nf], wk.mu);
            }
            let c = v * wk.w;
            for i in 0..k {
                for m in 0..=i {
                    g[at(i, m)] += c * x[i] * x[m];
                }
            }
        }
        (g, pearson, deviance, w_sum)
    }

    /// The buffer at the room with the replay not passed: latched once, and
    /// said once by the bank ([`Glm::take_room_notice`]).
    pub(super) fn reached_room(&mut self, j: usize) {
        let r = &mut self.refit[j];
        if !r.at_room {
            r.at_room = true;
            if self.room_notice.is_none() {
                self.room_notice = Some(j);
            }
        }
    }

    /// The slide (the module docs): the buffer's oldest
    /// [`crate::refit_rule::slide_block`] rows frozen at the try's fit `b`,
    /// their information and score at it added to the frozen sums, and
    /// freed. The recursion is not moved: it runs on from the last
    /// doubling's fit, which the next doubling's replay reads.
    pub(super) fn slide(&mut self, j: usize, cfg_r: &GlmCfg, b: &[f64]) {
        let _ = cfg_r;
        let nf = self.cfg.n_features;
        let k = self.cfg.k_total();
        let fam = self.cfg.family();
        let off = usize::from(self.cfg.fit_intercept);
        let width = self.cfg.buffer_width();
        let block = crate::refit_rule::slide_block(self.cfg.adaptive_cap_rows());
        let r = &mut self.refit[j];
        let n = (block as usize).min(r.rows.len() / width);
        if r.frozen == 0 {
            r.frozen_gram = vec![0.0; k * (k + 1) / 2];
            r.frozen_score = vec![0.0; k];
        }
        let decay = r.decay;
        let x = &mut self.work.x;
        for row in r.rows[..n * width].chunks_exact(width) {
            x[off..].copy_from_slice(&row[..nf]);
            let eta = self.cfg.eta_buffered(b, row);
            let Some(wk) = fam.working(eta, row[nf]) else {
                continue;
            };
            if wk.eta != eta {
                continue;
            }
            let v = row[nf + 1] * decay;
            let c = v * wk.w;
            // `c x̃'b + v s`: the row's working response's part, `x̃'b`
            // without its offset.
            let lin: f64 = x[..k].iter().zip(b).map(|(xi, bi)| xi * bi).sum();
            let h = c * lin + v * wk.score;
            for i in 0..k {
                for m in 0..=i {
                    r.frozen_gram[at(i, m)] += c * x[i] * x[m];
                }
                r.frozen_score[i] += h * x[i];
            }
        }
        r.rows.drain(..n * width);
        if r.rows.is_empty() {
            r.decay = 1.0;
        }
        r.frozen += n as u32;
    }
}

#[cfg(test)]
#[path = "adaptive_check_tests.rs"]
mod adaptive_check_tests;
