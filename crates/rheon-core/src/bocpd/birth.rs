//! Per-run birth-level prior for [`super::Bocpd`] (review 2026-12-11, REG-01;
//! FABLE-B §F7).
//!
//! Under [`BocpdPriorLevel::Fixed`], every run shares one prior mean `mu0`
//! (Adams & MacKay 2007). Under [`BocpdPriorLevel::Birth`], each newborn run
//! `r = 0` carries its own prior mean `mu_{0,r}` set to the stream's posterior
//! predictive mean at the moment the run is born, with prior precision
//! `kappa_0` (default `0.01`, jumps on the order of 10 within-segment standard
//! deviations). A stream whose level travels far from its first rows therefore
//! never blinds newly born runs, and adding a constant to every row leaves the
//! posterior unchanged.

use serde::{Deserialize, Serialize};

use super::{Bocpd, BocpdCfg, Run, log_sum_exp};

/// How each newborn run `r = 0` chooses its prior mean.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BocpdPriorLevel {
    /// Every run shares one prior mean `mu0` (explicit `mean_prior`, or the
    /// warm-up rows' sample mean). Default for serde so states saved before
    /// schema 74 restore as fixed-prior with no migration.
    #[default]
    Fixed,
    /// Each newborn run takes the stream's posterior predictive mean at its
    /// birth as its prior mean (`N(level_now, sigma^2 / kappa_0)`).
    Birth,
}

impl BocpdPriorLevel {
    /// Whether this level is the fixed-centre model (skipped when serializing
    /// [`super::BocpdCfgExtras`] so pre-existing states keep their bytes).
    #[inline]
    pub fn is_fixed(&self) -> bool {
        *self == Self::Fixed
    }
}

impl BocpdCfg {
    /// How each newborn run chooses its prior mean.
    #[inline]
    pub fn prior_level(&self) -> BocpdPriorLevel {
        self.extras
            .as_deref()
            .map_or(BocpdPriorLevel::Fixed, |e| e.prior_level)
    }

    /// Whether each newborn run carries its own birth-level prior mean.
    #[inline]
    pub(super) fn is_birth(&self) -> bool {
        self.prior_level() == BocpdPriorLevel::Birth
    }
}

impl Bocpd {
    /// Prior mean for `run`: its own birth level under [`BocpdPriorLevel::Birth`],
    /// otherwise the global `mu0`.
    #[inline]
    pub(super) fn run_mu0<'a>(&self, run: &'a Run, global: &'a [f64]) -> &'a [f64] {
        if self.cfg.is_birth() {
            run.prior_mean.as_slice()
        } else {
            global
        }
    }

    /// Seed the initial empty run's birth prior mean from the warm-up's
    /// [`super::DataPrior`] right before replaying the held rows.
    pub(super) fn seed_birth_prior(&mut self) {
        if let (Some(p), Some(r0)) = (&self.data_prior, self.runs.first_mut()) {
            r0.prior_mean.clear();
            r0.prior_mean.extend_from_slice(&p.mean);
        }
    }

    /// Copy the pre-row predictive mean (`anchor + mixed`) into `run.prior_mean`
    /// as the fallback birth level before pruning; [`Self::set_birth_prior`]
    /// overwrites it with the post-row predictive mean over surviving runs.
    pub(super) fn seed_empty_from_work(empty: &mut Run, anchor: &[f64], mixed: &[f64]) {
        empty.prior_mean.clear();
        empty
            .prior_mean
            .extend(anchor.iter().zip(mixed.iter()).map(|(&a, &o)| a + o));
    }

    /// Update the newborn empty run `runs[0].prior_mean` to the post-row
    /// posterior predictive mean over the surviving non-empty runs `runs[1..]`,
    /// anchored at the most probable surviving run so a large level keeps full
    /// precision.
    ///
    /// Because `logjoint[1..]` shifts by a single constant (`ln(1 - H)`) under
    /// per-row hazards vs. `0` under clock hazards, normalizing over `1..`
    /// produces the exact same birth mean under both hazard forms on regular
    /// steps, and guarantees `E[x_{t+1} | x_{1:t}] = mu_birth`.
    pub(super) fn set_birth_prior(&mut self) {
        if self.runs.len() <= 1 {
            return;
        }
        let tail_lj = &self.logjoint[1..];
        let mut best_off = 0usize;
        for i in 1..tail_lj.len() {
            if tail_lj[i] > tail_lj[best_off] {
                best_off = i;
            }
        }
        let z1 = log_sum_exp(tail_lj);
        if !z1.is_finite() {
            return;
        }
        let d = self.cfg.n_features;
        let mode_idx = 1 + best_off;
        // Take `work` out briefly so we can borrow `self.runs` and `self.cfg`
        // cleanly without allocating.
        let mut work = std::mem::take(&mut self.work);
        work.anchor.clear();
        work.mixed.clear();
        work.mixed.resize(d, 0.0);
        if self.known_var() {
            self.psi0_into(&mut work.psi0);
            let mode_run = &self.runs[mode_idx];
            for f in 0..d {
                work.anchor.push(self.known_var_mean_at(
                    mode_run,
                    &mode_run.prior_mean,
                    &work.psi0,
                    f,
                ));
            }
            for (&lj, run) in tail_lj.iter().zip(&self.runs[1..]) {
                let p = (lj - z1).exp();
                if p == 0.0 {
                    continue;
                }
                for (f, (o, &a)) in work.mixed.iter_mut().zip(work.anchor.iter()).enumerate() {
                    let m = self.known_var_mean_at(run, &run.prior_mean, &work.psi0, f);
                    *o += p * (m - a);
                }
            }
        } else {
            let k0 = self.cfg.prior_kappa;
            let mode_run = &self.runs[mode_idx];
            let mode_ratio = mode_run.n / (k0 + mode_run.n);
            work.anchor.extend(
                mode_run
                    .prior_mean
                    .iter()
                    .zip(&mode_run.mean)
                    .map(|(&m0, &rm)| m0 + mode_ratio * (rm - m0)),
            );
            for (&lj, run) in tail_lj.iter().zip(&self.runs[1..]) {
                let p = (lj - z1).exp();
                if p == 0.0 {
                    continue;
                }
                let ratio = run.n / (k0 + run.n);
                for (((o, &a), &m0), &rm) in work
                    .mixed
                    .iter_mut()
                    .zip(work.anchor.iter())
                    .zip(&run.prior_mean)
                    .zip(&run.mean)
                {
                    *o += p * ((m0 + ratio * (rm - m0)) - a);
                }
            }
        }
        let dst = &mut self.runs[0].prior_mean;
        dst.clear();
        dst.extend(
            work.anchor
                .iter()
                .zip(work.mixed.iter())
                .map(|(&a, &o)| a + o),
        );
        self.work = work;
    }
}
