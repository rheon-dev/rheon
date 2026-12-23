//! `glm`'s restart after a history of less than one row (docs/PLAN.md
//! task 870).
//!
//! On a row that teaches a target whose start has served a fit (its level
//! identified, and its refit run or a check of it tried), after the row's
//! prediction and before its decay, where the rows that taught the target,
//! aged by the row's decay, weigh less than one of their own, `λ w_target <
//! m` (`m` the rows' decayed mean weight, the ridge's [`crate::own_size`];
//! [`crate::refit_rule::forgotten`]), and less than the row itself, `λ
//! w_target < w`, the target starts again as [`Glm::new`] starts it --
//! `G`, `β`, its weights, the features' scales, its dispersion, its level
//! waiting and its refit of the first rows armed again -- and learns the
//! row as its first. The row's prediction is still the held fit's: it was
//! made before the row's target was known. A fit that has kept less than
//! one row of weight is a fit of nothing, and every reason the start guards
//! its first rows holds again.
//!
//! Carried on, the recursion failed in three steps, each under the log,
//! logit, probit and cloglog links: the features' spreads, read at the
//! decayed weights, fell to `λ W (s + d²)` (1e-4 of themselves after 20
//! half-lives), so the slopes' penalty all but vanished; the re-solve at
//! that penalty read the pull to the fits before, which is all `(G + P) β`
//! holds once `λ G` has decayed, as the rows' information, multiplying the
//! slopes by thousands; and the row, scored at that fit past the link's
//! clip, took the unpenalized intercept by `1/(λ G₀₀)` with no guard, after
//! which every row was scored at the clip, added no curvature, and moved
//! the intercept further as `G` decayed. A committed refit has nothing to
//! replace it, so no later row returned it: under a half-life of 200 rows,
//! a gap of 20 half-lives left 7 of 10 binomial streams and all 10 Gamma
//! streams withholding every row for good, 50 half-lives all three
//! families'; a stretch of 50 half-lives with the target null on the row
//! clock, 12 of 12. A refit still pending at the gap fails the same way,
//! its installed fit stepped by the penalty's re-solve, which the start's
//! cap of 1 does not hold: Poisson and Gamma streams of 100 to 1,200 rows
//! served predictions of `5·10¹²` and `5·10⁸` against means under 1.
//! Started again, every one serves as a new stream on the rows after the
//! gap does, to the bit from the second row after it.
//!
//! Below the line the recursion is sound as it stands (gaps of 6 to 8
//! half-lives, 1.1 to 4.5 rows left, latched none), and it counts no rows
//! and no gap: a long gap and a stretch of null targets are the same
//! condition. `m` is the rows' own mean weight, so a heavy row among unit
//! weights does not trigger it. The second clause, the history lighter
//! than the row, is what fails as `f = w / (λW + w)` goes to 1 -- the
//! spreads collapse by `1 - f` and the re-solve amplifies by `1 / (1 - f)`
//! -- and it is in the weights' units whatever `m` reads: a state saved
//! before `m` was kept loads with `m = 1`, and beside weights of `10⁻⁴` the
//! first clause alone read hundreds of rows as none and wiped them. A row
//! too light to trigger it is learned as before, and the next row reads the
//! line again. Before the first check of the refit a history of less than
//! one row is what the start's guards are for (every stream's second row
//! has one: its first, decayed by the step), so the line is not read there;
//! a target started again has tried no check, which keeps it from starting
//! again on the rows after. Where a refit was given up past the budget, the
//! start is the level's alone, and a target with neither a level nor a
//! refit has no start to return to. No field is added: the restart's buffer
//! grows to `max_state_bytes` again as at the start.
//!
//! Where a spec returns each group's refit reservation to its
//! `refit_budget` as the refits run, the reservation cannot be taken back
//! on a row of one group's stream that no other group's admission sees, so
//! a target of a spec with groups starts again with its refit armed only
//! while its group still holds the room (another of its refits still
//! waits), and otherwise with its refit given up, as a group past the
//! budget starts: its rows held to the start's cap of 1 for good, its level
//! waiting until its rows identify it. A spec with no groups has one stream
//! for its life and no other admission to see the room taken: its caller
//! tells the model the reservation is not returned, and takes it back
//! itself on the row's chunk.

use super::*;

impl Glm {
    /// Whether target `j`, on a row of weight `weight` that teaches it with
    /// decay `lam`, starts again (the module docs): its start has served a
    /// fit ([`Glm::started`]), and the rows that taught it, aged by the
    /// row's decay, weigh less than one of their own
    /// ([`crate::refit_rule::forgotten`]) and less than the row itself.
    pub(super) fn forgets(&self, j: usize, lam: f64, weight: f64) -> bool {
        #[cfg(test)]
        if self.work.no_restart {
            return false;
        }
        let held = lam * self.w_target[j];
        crate::refit_rule::forgotten(held, crate::own_size::of(&self.own_size, j))
            && held < weight
            && self.started(j)
            && !self.fresh(j)
    }

    /// Whether target `j` is as [`Glm::new`] left it, as far as a row can
    /// tell: no weight, no curvature, every coefficient 0 and no row
    /// buffered. It has no history to forget. (A history the decay has
    /// taken to exactly 0 still holds its coefficients.)
    fn fresh(&self, j: usize) -> bool {
        self.w_target[j] == 0.0
            && self.beta[j].iter().all(|&b| b == 0.0)
            && self.gram[j].iter().all(|&g| g == 0.0)
            && self.refit.get(j).is_none_or(|r| r.learned == 0)
    }

    /// Whether target `j`'s start has served a fit: its level is
    /// identified, and its refit of the first rows has run or has tried a
    /// check (a pending refit installs each check's fit and serves it, and
    /// steps it with the penalty's re-solve, which the start's cap of 1 does
    /// not hold). Before its first check, a history of less than one row is
    /// what the start is for (every stream's second row has one: its first,
    /// decayed by the step), and the start's guards hold it; reading the
    /// line there would start every stream again on its second row. The
    /// check is the hysteresis: a target started again has tried none, so
    /// it is not started again before its rows reach the first check, which
    /// a dense stream of a half-life above about one row always does. A
    /// refit given up past the budget lifts nothing (its cap is for good),
    /// so there the start is the level's alone; a target with neither a
    /// level nor a refit has no start to return to.
    pub(super) fn started(&self, j: usize) -> bool {
        if self.waits(j) {
            return false;
        }
        let levels = waits_for_level(&self.cfg);
        match self.refit.get(j) {
            Some(r) if r.done => !r.over_budget || levels,
            Some(r) => r.tried > 0,
            None => levels,
        }
    }

    /// Whether target `j`, started again, arms its refit of the first rows:
    /// its group holds the refit's room. Not where the refit was given up
    /// past the spec's budget, and, where the caller returns each group's
    /// reservation as its refits run ([`Work::refit_returned`]), not once
    /// every refit of the group has run: its room is then back in the
    /// budget, and a reservation taken again on a row of this group's
    /// stream is one no other group's admission could see. There the target
    /// starts again with its refit given up, as a group past the budget
    /// starts.
    pub(super) fn rearms(&self, j: usize) -> bool {
        self.refit.get(j).is_some_and(|r| !r.over_budget)
            && (!self.work.refit_returned
                || self.work.sibling_refit_pending
                || self.refit.iter().any(|r| !r.done))
    }

    /// Start target `j` again as [`Glm::new`] starts it (the module
    /// docs): its weights and their squares, its rows' mean weight, `G`,
    /// `β`, the features' scales and their weight, its dispersion, event and
    /// gate sums, its level waiting, its block
    /// on a cadence, and its refit armed again where [`Glm::rearms`] says
    /// so, given up otherwise. What the targets share -- the shared weight,
    /// the cadence's clock, the counts -- goes on.
    pub(super) fn restart(&mut self, j: usize) {
        let k = self.cfg.k_total();
        let nf = self.cfg.n_features;
        let m = self.cfg.n_targets;
        let rearm = self.rearms(j);
        self.w_target[j] = 0.0;
        self.w_target_d2[j] = 0.0;
        if self.w_target_sq.is_on() {
            self.w_target_sq.clear(j);
        }
        if self.kish.is_on() {
            self.kish.clear(j);
        }
        if let Some(u) = self.own_size.get_mut(j) {
            *u = 1.0;
            if crate::own_size::unit(&self.own_size) {
                self.own_size = Vec::new();
            }
        }
        self.reset_rows_share(j);
        self.gram[j].fill(0.0);
        self.beta[j].fill(0.0);
        if let Some(r) = self.refit.get_mut(j) {
            *r = GlmRefit::new();
            if !rearm {
                r.done = true;
                r.over_budget = true;
            }
        }
        self.x_square[j * nf..(j + 1) * nf].fill(0.0);
        self.x_weight[j] = 0.0;
        if let Some(mean) = self.x_mean.get_mut(j * nf..(j + 1) * nf) {
            mean.fill(0.0);
        }
        if let Some(d) = self
            .dispersion
            .get_mut(DISPERSION_SUMS * j..DISPERSION_SUMS * (j + 1))
        {
            d.fill(0.0);
        }
        if let Some(e) = self.obs_events.get_mut(j) {
            *e = 0.0;
        }
        if let Some(s) = self
            .risk_sums
            .get_mut(risk::RISK_SUMS * j..risk::RISK_SUMS * (j + 1))
        {
            s.fill(0.0);
        }
        if let Some(t) = self.tweedie_pos.get_mut(2 * j..2 * (j + 1)) {
            t.fill(0.0);
        }
        if waits_for_level(&self.cfg) {
            if self.level.is_empty() {
                self.level = vec![None; m];
            }
            self.level[j] = Some(Level::new(k, self.cfg.has_offset()));
        }
        if let Some(sc) = self.schedule.as_mut() {
            sc.held[j] = None;
        }
        if let Some(valid) = self.work.l_valid.get_mut(j) {
            *valid = false;
        }
        self.work.restarts += 1;
    }

    /// The targets started again since the model was made or restored
    /// (the module docs): not state, a
    /// count for the tests and for a caller who asks how often it happens.
    pub fn restarts(&self) -> u64 {
        self.work.restarts
    }
}
