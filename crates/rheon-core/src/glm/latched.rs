//! A target a long gap had stopped for good in a state of schema 75 or
//! before, started again once as the state is loaded (docs/PLAN.md task 915).
//!
//! The recursion of 2.2.0 and before could leave a fit so far past the
//! link's clip that no row moves it back (the module docs, *A history of less
//! than one row*): every row is scored at the clip, where a step of the free
//! intercept is tens at the most and the intercept stood at `10⁶` to `10¹²`.
//! `β` is a position and no decayed sum, so no later row, gap or decay forgets
//! it. The state alone shows it. With `c = β₀ + Σ β_i x̄_i` the fit at the
//! features' means, `(lo, hi)` the link's clip and `s_i` the features'
//! spreads,
//!
//! ```text
//! d = max(c − hi, lo − c),   S = Σ |β_i| √s_i,   z = d/S
//! start again  iff  d > 0  and  W/(1 + z²) < m
//! ```
//!
//! `W` the weight of the target's rows and `m` one row's. `x̄` and `s` are the
//! weighted moments of those rows, so `c` is their mean `η` and its standard
//! deviation is at most `S`, however the features are correlated (the
//! triangle inequality; the root of the summed squares is a bound only where
//! they are not). By Cantelli's inequality a share of at most `1/(1 + z²)` of
//! any distribution lies `z` standard deviations or more to one side of its
//! mean, so of the weight `W` less than one row lies inside the clip: the fit
//! has nothing it was read from that the link can tell apart. A steep fit
//! whose mean `η` is past the clip while many of its rows lie inside it, a
//! common one under the complementary log-log's clip of 3.4, is not one.
//!
//! It is read once, at the load, and only of a state older than schema 76: a
//! stream begun since can meet it too, in a long run of one class or at a true
//! log-mean past the clip, where there is no other fit to start for. Not read
//! where the features' means are not kept, which leaves their mean `η`
//! unknown.

use super::*;

impl Glm {
    /// Whether less than one row of target `j`'s weight lies inside the
    /// link's clip, by the fit's own means and spreads (the module docs).
    pub(super) fn past_the_clip(&self, j: usize) -> bool {
        let nf = self.cfg.n_features;
        if !self.cfg.keeps_means() || !self.cfg.link.defined_at_zero() {
            return false;
        }
        let mean = &self.x_mean[j * nf..(j + 1) * nf];
        let square = &self.x_square[j * nf..(j + 1) * nf];
        let centre = dot_aug(&self.beta[j], mean, true);
        let (lo, hi) = self.cfg.link.clip();
        let past = (centre - hi).max(lo - centre);
        let spread: f64 = self.beta[j][1..]
            .iter()
            .zip(square)
            .map(|(b, s)| b.abs() * s.sqrt())
            .sum();
        let one = crate::own_size::of(&self.own_size, j);
        past > 0.0 && self.w_target[j] * spread * spread < one * (spread * spread + past * past)
    }

    /// Target `j` as [`Glm::new`] leaves it, its refit of the first rows
    /// given up as one past the budget is ([`Glm::refit_give_up`]): a loaded
    /// state's budget holds no room for one. What the targets share, the
    /// weight, the clocks and the counts, goes on.
    pub(super) fn start_again(&mut self, j: usize) {
        let nf = self.cfg.n_features;
        self.w_target[j] = 0.0;
        self.w_target_d2[j] = 0.0;
        if self.w_target_sq.is_on() {
            self.w_target_sq.clear(j);
        }
        if self.kish.is_on() {
            self.kish.clear(j);
        }
        if let Some(size) = self.own_size.get_mut(j) {
            *size = 1.0;
        }
        self.reset_rows_share(j);
        self.gram[j].fill(0.0);
        self.beta[j].fill(0.0);
        if let Some(r) = self.refit.get_mut(j) {
            *r = GlmRefit::new();
            r.done = true;
            r.over_budget = true;
        }
        self.x_square[j * nf..(j + 1) * nf].fill(0.0);
        self.x_mean[j * nf..(j + 1) * nf].fill(0.0);
        self.x_weight[j] = 0.0;
        for (sums, n) in [
            (&mut self.dispersion, DISPERSION_SUMS),
            (&mut self.risk_sums, risk::RISK_SUMS),
            (&mut self.tweedie_pos, 2),
            (&mut self.obs_events, 1),
        ] {
            if let Some(own) = sums.get_mut(n * j..n * (j + 1)) {
                own.fill(0.0);
            }
        }
        if waits_for_level(&self.cfg) {
            if self.level.is_empty() {
                self.level = vec![None; self.cfg.n_targets];
            }
            self.level[j] = Some(Level::new(self.cfg.k_total(), self.cfg.has_offset()));
        }
        if let Some(sc) = self.schedule.as_mut() {
            sc.held[j] = None;
        }
    }
}
