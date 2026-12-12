//! Values a spec refuses because they mean nothing, each with the reason:
//! accepted until task 278 (the user's decision of 2026-10-25), and each did
//! something no one could want. Refused here, in the spec layer, rather than
//! in the core's configuration checks, so a state saved with one still
//! loads: a state carries its configuration, and the core checks it again
//! when it is restored.

use super::{ModelKind, Spec};

impl Spec {
    /// The `refit_budget` of a `huber`, `quantile` or `sgd(loss="huber")`
    /// spec whose settings run no refit (a refit count of 0, an infinite
    /// cut, the sum-scale prior): it bounds nothing, as on `glm` and
    /// `expectile`, where the model's configuration refuses it. On these
    /// three, which 2.0.0 released, a state saved with one must still load,
    /// so a new bank refuses it ([`crate::Bank::new`]) and a loaded one is
    /// told by a notice (review 584, X5-6's SPEC-10 (3)).
    pub fn refit_budget_runs_nothing(&self) -> bool {
        let (ModelKind::Huber { refit_budget, .. }
        | ModelKind::Quantile { refit_budget, .. }
        | ModelKind::Sgd { refit_budget, .. }) = &self.model
        else {
            return false;
        };
        if refit_budget.is_none() {
            return false;
        }
        let inf = rheon_core::Decay::Halflife(f64::INFINITY);
        let built = match &self.model {
            ModelKind::Huber { .. } => crate::stream::huber_model(self, inf),
            ModelKind::Quantile { .. } => crate::stream::quantile_model(self, inf),
            _ => crate::stream::sgd_model(self, inf),
        };
        match built {
            Ok(crate::stream::AnyModel::Robust(m)) => {
                m.cfg().refit_rows == 0 && m.cfg().refit_clock.is_none()
            }
            Ok(crate::stream::AnyModel::Sgd(m)) => {
                m.cfg().refit_rows == 0 && m.cfg().refit_clock.is_none()
            }
            _ => false,
        }
    }

    /// What a `refit_budget` that bounds nothing is told, in the words of
    /// `glm`'s and `expectile`'s refusal.
    pub(crate) fn refit_budget_runs_nothing_words(&self) -> String {
        format!(
            "spec {:?}: refit_budget bounds the memory of the refit of each group's first rows, \
             but with these settings the spec runs no refit, so it bounds nothing. Leave \
             refit_budget out, or turn the refit on.",
            self.name
        )
    }

    /// The refusals, in the order a spec meets them: `min_weight` first, as
    /// a common parameter, and then the model's own.
    pub(super) fn refuse_values_that_mean_nothing(&self) -> Result<(), String> {
        // Every problem at once: none of these reads what another refuses.
        let mut no = rheon_core::Refusals::new();
        // A floor at `inf` never opens: every row withheld for good while the
        // model learns from each, said only by a notice a half-life after
        // the stream settles.
        // `-inf` is below 0, which the range check says.
        if self.min_periods_per_target().contains(&f64::INFINITY) {
            let is = if matches!(self.min_weight, Some(super::FloatOrList::List(_))) {
                "one of its values is inf"
            } else {
                "it is inf"
            };
            no.refuse(format!(
                "spec {:?}: min_weight must be finite, but {is}, a floor no weight reaches, so \
                 every prediction would stay withheld. Set min_weight to the weight the model \
                 must have learned before it predicts, or leave it out for the model's \
                 default.",
                self.name
            ));
        }
        // A refit's buffer is held at its full size from a target's first
        // learned row, so its count sizes an allocation before any row is
        // seen, and `refit_budget = inf` bounds nothing: `2^32 − 1` rows
        // reserved 172 GB at one feature and aborted the process
        // (`rheon_core::MAX_REFIT_ROWS`).
        let refit_rows = match &self.model {
            ModelKind::Huber {
                huber_refit_rows, ..
            }
            | ModelKind::Sgd {
                huber_refit_rows, ..
            } => Some(("huber_refit_rows", *huber_refit_rows)),
            ModelKind::Quantile {
                quantile_refit_rows,
                ..
            } => Some(("quantile_refit_rows", *quantile_refit_rows)),
            // `marginal`'s bin refit reserves its rows the same way, three
            // buffers of them (review 584, P3-8).
            ModelKind::Marginal { bin_refit_rows, .. } => Some(("bin_refit_rows", *bin_refit_rows)),
            _ => None,
        };
        // That count is the default's bound, not a ceiling (PLAN 700): a
        // written `max_state_bytes` lifts it to as many rows as the cap holds
        // in every buffer the spec keeps, at `(features + 10) · 8` bytes a
        // row (the MAD's 48 bytes counted whatever the scale), so the
        // reservation stays within the cap; a `u32` counts them in any case.
        if let Some((key, Some(rows))) = refit_rows {
            let cap = self.state_cap_given();
            let buffers = (self.m() as u64)
                .saturating_mul(self.decays().map_or(1, |d| d.len()) as u64)
                .saturating_mul(if key == "bin_refit_rows" { 3 } else { 1 })
                .max(1);
            let row = (self.k() as u64).saturating_add(10).saturating_mul(8);
            let max = rheon_core::count_most(
                rheon_core::MAX_REFIT_ROWS as usize,
                row.saturating_mul(buffers),
                cap,
            )
            .min(u32::MAX as usize);
            if rows as usize > max {
                no.refuse(format!(
                    "spec {:?}: {key} must be at most {max}, but it is {rows}: the refit \
                     reserves memory for all its rows from a target's first learned row. Lower \
                     {key} to {max} or below{}.",
                    self.name,
                    rheon_core::lift_clause(cap, &format!("{} bytes a row", row * buffers))
                ));
            }
        }
        match &self.model {
            // The dead rule halves the source cluster and gives the freed
            // centre the other half, so with the source at an equal share
            // `weight_sum / k` both start at `weight_sum / (2k)`: the floor
            // itself at 0.5, and each check then re-places one of them on
            // the far rows (task 278, batch 33: over 50 seeds, no cascade at
            // 0.45, 3 at 0.5, 29 at 0.6, all 50 at 0.9). At 1 or above the
            // lightest centre, never above the mean share, is "dead" at
            // every check whatever the clusters. A value that is not finite
            // is the next check's.
            ModelKind::KMeans { dead_frac, .. } => {
                if let Some(v) = dead_frac.filter(|v| v.is_finite() && *v >= 0.5) {
                    no.refuse(format!(
                        "spec {:?}: dead_frac must be below 0.5, but it is {v}: a re-placed \
                         center starts at half the weight of the cluster it splits from, so at \
                         0.5 or above it can start at or below the floor dead_frac sets and be \
                         re-placed again at the next split-merge check. Set dead_frac below \
                         0.5, such as the default 0.05.",
                        self.name
                    ));
                }
            }
            // An empty list is one open bin: no response curve and no cut to
            // report. One feature left without edges beside others that have
            // them is a request that runs (that feature reports its single
            // bin), but when every list is empty the binned view holds
            // nothing at all, which no caller asks for on purpose.
            ModelKind::Marginal { bin_edges, .. } => {
                if bin_edges
                    .as_ref()
                    .is_some_and(|e| !e.is_empty() && e.iter().all(Vec::is_empty))
                {
                    no.refuse(format!(
                        "spec {:?}: bin_edges gives no feature an edge, so each feature would \
                         be one open bin, with no response curve and no split to report. Give at \
                         least one feature an edge, or leave bin_edges out for no bins.",
                        self.name
                    ));
                }
            }
            // The Bartlett estimate weights lag `l` by `1 − l/γ` for `l < γ`,
            // over a span of `window_rows` rows whose last lag is
            // `window_rows − 1`. At `γ = window_rows` every lag the span has
            // is weighted; past it no lag is added, and the weights only
            // flatten toward 1, where the centred moments' lags sum to 0 and
            // the long-run variance with them: a statistic that grows with
            // the bandwidth, not the data. `"window"` takes no bandwidth,
            // which the model's own check says.
            ModelKind::CorrChange {
                kind,
                bandwidth: Some(b),
                window_rows: Some(m),
                ..
            } if kind.as_deref() != Some("window") && b > m => {
                no.refuse(format!(
                    "spec {:?}: bandwidth must be at most window_rows ({m}), but it is {b}: \
                     past window_rows there is no further lag to weight, and the statistic \
                     grows with the bandwidth rather than with the data. Lower bandwidth to \
                     {m} or below.",
                    self.name
                ));
            }
            _ => {}
        }
        no.finish()
    }
}
