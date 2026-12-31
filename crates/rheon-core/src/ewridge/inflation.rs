//! The noise gate's read of a row, `sqrt(1 + edf / n_kish)` per slot
//! ([`OnlineModel::error_inflation_into`]), and the point where the bank may
//! decline it: a row on which every target is below its `min_weight` floor,
//! where the floor withholds every prediction first and the gate's verdict
//! reaches nothing, need not take a solve's shares (`O(k^3)`) to read it.

use super::*;

impl EwRidge {
    /// [`Self::inflation_into`] with an optional explicit cold-start prior
    /// slice (`n_targets * k_total`, for `&self` scoring with `prior_from`).
    pub fn inflation_with_prior_into(
        &self,
        prior_pre: Option<&[f64]>,
        out: &mut Vec<f64>,
        limit: f64,
    ) -> bool {
        self.inflation_unless_moot(prior_pre, out, limit, None)
    }

    /// The gate's read of a row ([`OnlineModel::error_inflation_gate_into`])
    /// that gives up, returning `false` as a model with no gate does, at the
    /// one point where it would take a solve's shares (`O(k^3)`) while every
    /// target's weight is below its floor in `floors`: the floor withholds
    /// every prediction of such a row first, so its verdict reaches nothing.
    /// The caller decides that the verdict is unread for the row's other
    /// reasons (the bank's `gate_moot`); a read that needs no shares is made
    /// as ever, and none is taken before the give-up.
    pub fn gate_unless_moot(
        &self,
        x: &[f64],
        out: &mut Vec<f64>,
        limit: f64,
        floors: &[f64],
    ) -> bool {
        let read = self.inflation_unless_moot(None, out, limit, Some(floors));
        if read && self.identify_limit.is_some() {
            self.fold_row_gate(x, out, limit);
        }
        read
    }

    fn inflation_unless_moot(
        &self,
        prior_pre: Option<&[f64]>,
        out: &mut Vec<f64>,
        limit: f64,
        moot: Option<&[f64]>,
    ) -> bool {
        let (m, nc) = (self.cfg.n_targets, self.cfg.n_combos());
        out.clear();
        out.resize(m * nc, f64::INFINITY);
        let weights = self.window_weights();
        let (n_eff, wj) = match weights.as_ref() {
            Some((w, wj)) => (*w, wj.as_slice()),
            None => (self.acc.cross.w, self.acc.wj.as_slice()),
        };
        // Under the bound the statistic reads the fit, and `min_weight`,
        // the bank's gate, names its own rows (RUN-03): below it the
        // in-sample form read infinite, which a gate named as its own.
        if n_eff < self.cfg.min_weight && !self.inflation_form.is_bound() {
            return true;
        }
        // Cold-start targets (`W_j == 0`) borrowing directly from a valid
        // causal parent prior incur zero child estimation variance (`1.0`).
        if self.cfg.prior_weight.is_some() && self.cold_start_identified() {
            for j in 0..m {
                if wj[j] <= 0.0 && self.cold_prior_for(prior_pre, j).is_some() {
                    for c in 0..nc {
                        out[j * nc + c] = 1.0;
                    }
                }
            }
        }
        if self.beta.is_none() || self.ready.edf.len() != m * nc {
            return true;
        }
        let pairwise = self.cfg.target_gaps == TargetGaps::Pairwise;
        let own = if pairwise {
            self.pairwise_sizes()
        } else {
            Vec::new()
        };
        let live = (!pairwise).then(|| self.gram_kish());
        for j in 0..m {
            let size = match &live {
                Some(kish) => kish.of(self.acc.grams.of[j]),
                None => own.get(j).copied().flatten(),
            };
            let Some(n) = size else {
                continue;
            };
            for c in 0..nc {
                let slot = j * nc + c;
                if self.slot_ill(slot) {
                    out[slot] = f64::NAN;
                    continue;
                }
                // Either form rises with `edf`, so a bound below `limit`
                // decides the gate as the exact value would.
                let form = self.form_of(j);
                if let Some(bound) = self.ready.edf_bound_at(slot)
                    && let Some(ratio) = form.ratio(bound, n)
                    && ratio < limit
                {
                    out[slot] = ratio;
                    continue;
                }
                if let Some(floors) = moot
                    && self.ready.edf_untaken(slot)
                    && self.all_targets_below(floors)
                {
                    return false;
                }
                if let Some(ratio) = form.ratio(self.ready.edf_at(slot), n) {
                    out[slot] = ratio;
                }
            }
        }
        true
    }

    /// Whether target `j`'s standing solve had a valid dynamic prior. The
    /// solve's own record under a finite half-life
    /// ([`settle::PriorClock::solved_w`]); elsewhere the prior held, which is
    /// the solve's, since a learned row that brings or takes the prior solves
    /// ([`Self::commit_step_priors`]).
    pub(super) fn solved_with_prior(&self, j: usize) -> bool {
        if self.cfg.prior_weight.is_none() {
            return false;
        }
        let solved = self
            .prior_clock
            .as_deref()
            .and_then(|pc| pc.solved_w.get(j));
        solved.map_or_else(
            || {
                let held = self.dynamic_prior.as_deref().map(|f| f.0.as_slice());
                prior::valid_prior_of(held, j, self.cfg.k_total()).is_some()
            },
            |&w| w >= 0.0,
        )
    }

    /// The statistic target `j`'s standing fit is gated by. A fit solved
    /// under a prior is read given it, so `edf / n` (the bound's
    /// `p / (n - p - 1)` counts no prior's rows), and its spread is folded
    /// unscaled. A fit solved with none is the plain fit, and reads what the
    /// same model alone reads.
    fn form_of(&self, j: usize) -> crate::InflationForm {
        if self.solved_with_prior(j) {
            crate::InflationForm::InSample
        } else {
            self.inflation_form
        }
    }

    /// Whether target `j`'s residual on the row about to be read is folded
    /// unscaled: predicted from a prior alone, before any row of its own, or
    /// by a fit solved under one ([`Self::form_of`]).
    pub(super) fn read_under_prior(&self, j: usize) -> bool {
        let older = self.older();
        if older.map_or(self.acc.wj[j], |o| o.weight_of(&self.acc, j)) <= 0.0 {
            self.cold_prior_for(None, j).is_some()
        } else {
            self.solved_with_prior(j)
        }
    }

    /// Whether slot `s` holds a fit solved under a prior: every coefficient
    /// a number, and [`Self::solved_with_prior`].
    pub fn fit_under_prior(&self, s: usize) -> bool {
        let fit = self.beta.as_ref().and_then(|b| b.0.get(s));
        fit.is_some_and(|b| b.iter().all(|v| v.is_finite()))
            && self.solved_with_prior(s / self.cfg.n_combos())
    }

    /// The slots whose bounded fit under a prior has no readiness for the
    /// gate to read, because the build that solved it kept none: 2.2.0's
    /// solve under `coef_min`, `coef_max` or `coef_sum` with a prior wrote
    /// its coefficients and cleared the slot's readiness. Such a slot holds a
    /// fit, no `edf` and no system. This build leaves none: a solve that
    /// gives a fit records its `edf`, or names the system it failed on
    /// ([`Self::name_unread_fits`]), and one that clears a slot for want of
    /// rows leaves it no fit. The next solve of the slot ends it, and until
    /// then a save writes it back as it came. Empty, with no allocation, for
    /// every model but a bounded one under a prior.
    pub fn unjudged_slots(&self) -> Vec<usize> {
        if self.cfg.constraint.is_none() || self.cfg.prior_weight.is_none() {
            return Vec::new();
        }
        let Some(beta) = &self.beta else {
            return Vec::new();
        };
        (0..self.ready.system_of.len())
            .filter(|&s| self.ready.unread(s) && beta[s].iter().all(|v| v.is_finite()))
            .collect()
    }

    /// Whether the model's own weight floor withholds every slot, readiness
    /// or none: the in-sample form's `min_weight`, which 2.1.0's states hold
    /// where the spec gave none.
    pub fn below_in_sample_floor(&self) -> bool {
        !self.inflation_form.is_bound() && self.n_eff() < self.cfg.min_weight
    }

    /// Of `readers`' slots in combo `ci`, just solved under bounds and a
    /// prior: one whose bounded solve gave a fit where the unbounded system
    /// did not factorize, on the slot's first solve, has no `edf` to gate it
    /// by. It names that system, `at`, as a fit withheld for its condition
    /// does, so the gate withholds it and [`Self::unjudged_slots`] does not
    /// take it for a fit an earlier build kept no readiness of.
    pub(super) fn name_unread_fits(
        &self,
        readers: &[usize],
        (ci, nc): (usize, usize),
        at: usize,
        beta: &[Vec<f64>],
        ready: &mut Readiness,
    ) {
        for &j in readers {
            let slot = j * nc + ci;
            if ready.unread(slot) && beta[slot].iter().all(|v| v.is_finite()) {
                ready.system_of[slot] = at;
            }
        }
    }

    /// Whether every target's weight is below its floor in `floors`, and
    /// there is a target: the check the step's per-target gate makes on the
    /// weights [`OnlineModel::target_n_eff_into`] reports, read straight from
    /// the sums where there is no window (a window reads its own at the cut,
    /// so here `false`). Read-only, and no list built.
    pub fn all_targets_below(&self, floors: &[f64]) -> bool {
        self.win.is_none()
            && !self.acc.wj.is_empty()
            && self
                .acc
                .wj
                .iter()
                .enumerate()
                .all(|(t, &w)| floors.get(t).is_some_and(|f| w < *f))
    }
}

impl Readiness {
    /// Slot `s` has no `edf`, none pending and no system named.
    fn unread(&self, s: usize) -> bool {
        self.system_of[s] == usize::MAX
            && self.edf[s].is_nan()
            && !matches!(self.pending.get(s), Some(Some(_)))
    }

    /// Slot `s`'s solve has shares nothing has taken yet, so reading its
    /// `edf` does the `O(k^3)` work.
    pub(super) fn edf_untaken(&self, s: usize) -> bool {
        matches!(self.pending.get(s), Some(Some(p)) if p.shares.get().is_none())
    }
}
