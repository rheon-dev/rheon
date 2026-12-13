//! `bocpd`'s warm-up over a span of the clock (docs/PLAN.md task 538): the
//! learned rows from the first through the first at least `warm_clock`
//! clock units after it, once they are at least two
//! ([`crate::clock_span::start_due`]), held to the group's `max_state_bytes` as
//! they come ([`crate::clock_span::HeldCap`]). Out of `bocpd.rs`, which
//! stands at the repository's size cap for a source file.

use super::{Bocpd, BocpdCfg, BocpdEmission};
use crate::clock_span::HeldCap;

impl BocpdCfg {
    /// The span's own refusals: not finite or not above 0, beside both
    /// priors, beside `warm_rows`.
    pub(super) fn check_warm_clock(&self, no: &mut crate::Refusals) {
        if let Some(d) = self.warm_clock {
            if !(d.is_finite() && d > 0.0) {
                no.refuse(format!(
                    "bocpd: warm_span must be a finite number of clock units above 0, but it \
                 is {d}. Give the span of clock whose rows set the prior, or leave it out \
                 for warm_rows."
                ));
            }
            if !self.warms_up() {
                no.refuse(
                    "bocpd: warm_span sets the prior from the first rows, but mean_prior and \
                 covariance_prior are both given, so it has nothing to set. Leave out \
                 warm_span, or one of the two priors.",
                );
            }
            if self.warm_rows.is_some() {
                no.refuse(
                    "bocpd: warm_span and warm_rows are two warm-ups, and the prior is set \
                 once. Leave one of them out.",
                );
            }
        }
    }
}

impl Bocpd {
    /// The bytes of the warm-up's rows at `rows` rows, `(d + 4) · 8` a row,
    /// as the limit counts them.
    pub(super) fn warm_bytes(&self, rows: usize) -> u64 {
        (rows as u64)
            .saturating_mul((self.cfg.n_features as u64).saturating_add(4))
            .saturating_mul(8)
    }

    /// The warm-up's cap in bytes: `max_state_bytes`, the group's cap,
    /// else every model's default (review 584, X3 rule 2; it was 256 MiB a
    /// group, a thousand times the runs it seeds).
    pub(super) fn warm_cap(&self) -> u64 {
        self.cap_for_test
            .or_else(|| self.cfg.max_state_bytes())
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    /// Hold the warm-up to `bytes` in place of its cap, for a test.
    #[cfg(test)]
    pub(crate) fn set_cap_for_test(&mut self, bytes: u64) {
        self.cap_for_test = Some(bytes);
    }

    pub(super) fn held_cap(&mut self) -> HeldCap<'_> {
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    /// Weights, run statistics, log-joint, and byte caps checked on load
    /// (review 2026-11-23, STATE-3).
    pub(super) fn check_loaded(&self) -> Result<(), crate::StateError> {
        let active_cap = if self.warming() {
            self.warm_cap()
        } else {
            self.run_cap()
        };
        if (self.warm_first.is_some() && self.cfg.warm_clock.is_none())
            || (self.over.is_some() && self.warming() && self.cfg.warm_clock.is_none())
            || self.over.is_some_and(|b| b <= active_cap)
        {
            return Err(crate::model::damaged(
                "bocpd",
                "its saved values have the wrong shape",
            ));
        }
        let d = self.cfg.n_features;
        let full = self.cfg.emission == BocpdEmission::Gaussian;
        let non_neg = |v: f64| v.is_finite() && v >= 0.0;
        // A run's length is a count of rows, whole, and the fold keeps none
        // past `max_run - 1` (review 2026-12-05, IMP-12).
        let cap = (self.cfg.max_run - 1) as f64;
        let runs_ok = self.runs.iter().all(|r| {
            let m2_ok = if full {
                (0..d).all(|i| non_neg(r.m2[i * d + i]))
            } else {
                r.m2.iter().copied().all(non_neg)
            };
            non_neg(r.len)
                && r.len <= cap
                && r.len.fract() == 0.0
                && non_neg(r.n)
                && (r.n == 0.0 || r.len > 0.0)
                && m2_ok
                && r.prior_mean.iter().all(|v| v.is_finite())
        });
        let warm_ok = self
            .warm
            .iter()
            .all(|r| r.weight.is_finite() && r.weight > 0.0 && non_neg(r.d_clock));
        let joint_ok = self
            .logjoint
            .iter()
            .all(|&l| !l.is_nan() && l < f64::INFINITY)
            && self.logjoint.iter().any(|l| l.is_finite());
        let weights_ok = non_neg(self.n_eff)
            && non_neg(self.w_mean)
            && non_neg(self.w_rows)
            && ((self.w_rows == 0.0) == (self.w_mean == 0.0))
            && non_neg(self.warm_gap)
            && runs_ok
            && warm_ok
            && joint_ok;
        if !weights_ok {
            return Err(crate::model::damaged(
                "bocpd",
                "its saved weights hold a value no stream writes",
            ));
        }
        if self.cfg.warm_clock.is_some() {
            let bytes = self.warm_bytes(self.warm.len());
            let cap = self.warm_cap();
            if bytes > cap {
                return Err(crate::model::damaged(
                    "bocpd",
                    format!("it holds {bytes} bytes, past its warm-up cap of {cap}"),
                ));
            }
        }
        if !self.warming() {
            let bytes = self.run_bytes(self.runs.len());
            let cap = self.run_cap();
            if bytes > cap {
                return Err(crate::model::damaged(
                    "bocpd",
                    format!("it holds {bytes} bytes of live runs, past max_state_bytes of {cap}"),
                ));
            }
        }
        Ok(())
    }
}

impl Bocpd {
    /// The cap the state is held to now: the warm-up's while it warms up,
    /// the runs' after.
    pub(super) fn active_cap(&self) -> u64 {
        if self.warming() {
            self.warm_cap()
        } else {
            self.run_cap()
        }
    }

    /// [`crate::OnlineModel::take_state_warning`].
    pub(super) fn take_warning(&mut self) -> Option<(u64, u64)> {
        let cap = self.active_cap();
        self.warning.take().map(|b| (b, cap))
    }

    /// [`crate::OnlineModel::set_state_cap`]: the group's cap, in the
    /// extras (review 584, P5-1).
    pub(super) fn set_cap(&mut self, cap: Option<u64>) {
        match (self.cfg.extras.as_deref_mut(), cap) {
            (Some(e), _) => e.max_state_bytes = cap,
            (None, Some(_)) => {
                self.cfg.extras = Some(Box::new(super::BocpdCfgExtras {
                    max_state_bytes: cap,
                    ..Default::default()
                }));
            }
            (None, None) => {}
        }
    }

    /// [`crate::OnlineModel::held_state`]: the live runs are a summary that
    /// sheds its runs of least mass at the cap, so only a warm-up over a span
    /// is a state the cap refuses.
    pub(super) fn warm_held(&self) -> Option<(u64, u64)> {
        (self.warming() && self.cfg.warm_clock.is_some())
            .then(|| (self.warm_bytes(self.warm.len()), self.warm_cap()))
    }

    /// [`crate::OnlineModel::grown_bytes`]: the live runs and the warm-up's
    /// rows as they stand.
    pub(super) fn grown(&self) -> u64 {
        self.run_bytes(self.runs.len())
            .saturating_add(self.warm_bytes(self.warm.len()))
    }

    /// [`crate::OnlineModel::state_row_bytes`].
    pub(super) fn warm_row_bytes(&self) -> Option<u64> {
        (self.warming() && self.cfg.warm_clock.is_some()).then(|| {
            self.warm_bytes(self.warm.len() + 1)
                .saturating_sub(self.warm_bytes(self.warm.len()))
        })
    }
}
