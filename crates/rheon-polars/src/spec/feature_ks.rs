//! The clock form of the feature KS check (`feature_ks_window_size`,
//! `feature_ks_recent_span`; PLAN 538): its refusals and its cap.

use super::Spec;

impl Spec {
    /// The clock form's refusals: both of its spans or neither, never beside
    /// the rows form, a model with features, each span finite and above 0,
    /// and the window longer than the recent span. The rows form's own are
    /// read where they were.
    ///
    /// A span's value is refused first, so its refusal names what is wrong
    /// with it whatever else is; `values_only` where the keys are refused
    /// already (a kind with no coefficients of its features).
    pub(super) fn check_feature_ks_clock(&self, no: &mut rheon_core::Refusals, values_only: bool) {
        let name = &self.name;
        let mut ok = true;
        for (key, s) in [
            ("feature_ks_window_size", &self.feature_ks_window_size),
            ("feature_ks_recent_span", &self.feature_ks_recent_span),
        ] {
            let Some(s) = s else { continue };
            if !(s.value().is_finite() && s.value() > 0.0) {
                ok = false;
                no.refuse(format!(
                    "spec {name:?}: {key} must be a finite span above 0, but it is {s}. Set it to \
                     a positive number of clock units, or a duration on a temporal clock."
                ));
            }
        }
        if values_only {
            return;
        }
        let rows = self.feature_ks_window_rows.is_some() || self.feature_ks_recent_rows.is_some();
        let clock = self.feature_ks_window_size.is_some() || self.feature_ks_recent_span.is_some();
        if rows && clock {
            no.refuse(format!(
                "spec {name:?}: feature_ks_window_rows and feature_ks_recent_rows count rows, and \
                 feature_ks_window_size and feature_ks_recent_span are spans of the clock: they \
                 are two forms of one check, and it takes one. Leave out one pair."
            ));
            return;
        }
        let (w, r) = match (&self.feature_ks_window_size, &self.feature_ks_recent_span) {
            (None, None) => return,
            (Some(_), None) => {
                no.refuse(format!(
                    "spec {name:?}: feature_ks_window_size requires feature_ks_recent_span, the \
                     newest part of the window tested against the rest. Set \
                     feature_ks_recent_span, or leave out feature_ks_window_size."
                ));
                return;
            }
            (None, Some(_)) => {
                no.refuse(format!(
                    "spec {name:?}: feature_ks_recent_span requires feature_ks_window_size, the \
                     span the two samples are taken from. Set feature_ks_window_size, or leave \
                     out feature_ks_recent_span."
                ));
                return;
            }
            (Some(w), Some(r)) => (w, r),
        };
        if self.k() == 0 {
            no.refuse(format!(
                "spec {name:?}: feature_ks_window_size and feature_ks_recent_span watch each \
                 feature's distribution, but {} has no features. Leave them out.",
                self.model.kind_name()
            ));
            return;
        }
        if let (true, Some((wk, rk))) = (ok, self.feature_ks_spans()) {
            let longer = match (wk.ns, rk.ns) {
                (Some(a), Some(b)) => a > b,
                _ => wk.units > rk.units,
            };
            if !longer {
                no.refuse(format!(
                    "spec {name:?}: feature_ks_window_size ({w}) must be longer than \
                     feature_ks_recent_span ({r}), leaving a reference span before the recent \
                     one. Lengthen feature_ks_window_size or shorten feature_ks_recent_span."
                ));
            }
        }
    }

    /// The bytes each instance's clock-form rings may hold: the counter's
    /// line where the group has one (the group's sum is what is checked);
    /// else the group's share (`max_state_bytes`, or its part of a cap
    /// several parts share) over the instances, each of which holds its own.
    pub fn feature_ks_clock_cap(&self) -> u64 {
        if let Some(c) = self.counter() {
            return c.cap;
        }
        let instances = self.decays().map_or(1, |d| d.len()).max(1) as u64;
        self.feature_ks_clock_group_cap() / instances
    }

    /// The group's bytes for the clock-form rings of all its instances.
    pub fn feature_ks_clock_group_cap(&self) -> u64 {
        self.part_cap().unwrap_or_else(|| self.state_cap())
    }

    /// The number of instances, each with its own rings.
    pub fn feature_ks_instances(&self) -> u64 {
        self.decays().map_or(1, |d| d.len()).max(1) as u64
    }

    /// The blocks of an instance's feature KS buffer: `ks_stat` and `ks_p`
    /// for each feature, and under the clock form the two samples' sizes.
    pub fn feature_ks_units(&self) -> usize {
        if !self.has_feature_ks() {
            return 0;
        }
        2 * self.k() + if self.feature_ks_clocked() { 2 } else { 0 }
    }
}
