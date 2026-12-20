//! One counter for a group's parts that refuse at its cap.
//!
//! `max_state_bytes` is what one group may hold in all. The parts its
//! settings size (`settings_parts`) take their bytes off the top. Of the
//! parts the data sizes, two kinds meet the cap differently:
//!
//! - A part that **refuses** at the cap -- a model's window or refit buffer
//!   over a span of the clock, a conformal p-value ring over a span, the
//!   calibration's clock rings, the rows held for their labels -- stops the
//!   bank at the row that would take it past. Nothing it emits depends on
//!   how much room it had, so these parts share one count: a row is taken
//!   while their sum after it stays within what is left, `B`.
//! - A part whose cap changes what it computes -- a sketch that collapses,
//!   a start whose length is its room, a tree that stops growing, a refit
//!   that gives up -- and an instance whose state its settings fix keep a
//!   fixed allotment, today's even share, set at the call: a sibling's
//!   rows must not move their outputs.
//!
//! An even split held the sum by a sufficient condition, each part under
//! `B / n`; the counter holds the condition itself, so it takes every row
//! the split took, and more. A group with one such part is the split's own
//! case, and runs as it did.

use super::{ModelKind, Spec};

/// The counter of a group under a given `max_state_bytes`
/// ([`Spec::counter`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counter {
    /// What the parts on the counter may hold together: the cap less the
    /// settings' parts and the allotments.
    pub cap: u64,
    /// Whether the model instances are on it.
    pub models: bool,
    /// The bytes each model instance is built within, where it is: what is
    /// left, less the empty rings' and clock slots' bytes, over the
    /// instances alone.
    pub build: Option<u64>,
    /// The bytes the settings' parts take.
    pub settings: u64,
    /// The bytes the parts on allotments take.
    pub allotments: u64,
    /// The empty rings' and clock slots' bytes, which the instances are
    /// built beside.
    pub empty: u64,
}

impl Spec {
    /// Whether a model of this kind meets the cap only by refusing the row
    /// past it: a window or a refit buffer over a span of the clock, a
    /// warm-up over a span, a sliding distinct sketch. Each kind left out
    /// reads its cap for something else too -- `dist_fit`'s start, `garch`'s
    /// and `dcc`'s warm buffers, `bocpd`'s runs, `dependence`'s margins,
    /// `ddsketch`'s buckets, a tree's growth, `gmm`'s start, an adaptive
    /// refit -- or holds no state the data sizes.
    fn kind_refuses_at_cap(&self) -> bool {
        // `kalman`'s smoother on the clock: its ring of the last span's
        // observations.
        self.smooth_span().is_some() && matches!(self.model, ModelKind::Kalman { .. })
            || matches!(
                self.model,
                ModelKind::Isotonic { .. }
                    | ModelKind::Hawkes { .. }
                    | ModelKind::Realized { .. }
                    | ModelKind::PowerVariation { .. }
                    | ModelKind::EwmMoments { .. }
                    | ModelKind::Expectile { .. }
                    | ModelKind::Glm { .. }
                    | ModelKind::Multinomial(_)
                    | ModelKind::Ordinal(_)
                    | ModelKind::Huber { .. }
                    | ModelKind::Quantile { .. }
                    | ModelKind::Sgd { .. }
                    | ModelKind::Krls(_)
                    | ModelKind::KnnRegressor(_)
                    | ModelKind::KnnClassifier(_)
                    | ModelKind::CorrChange { .. }
                    | ModelKind::Hmm { .. }
                    | ModelKind::KMeans { .. }
                    | ModelKind::Audit { .. }
            )
    }

    /// Whether the conformal p-value rings hold a span of the clock, whose
    /// rows the data number (a ring of rows is sized by its setting).
    pub fn conformal_p_clocked(&self) -> bool {
        self.emit_conformal_p
            && (self.conformal_p_window_size.is_some() || self.conformal_p_default_span().is_some())
    }

    /// The counter of this group's parts that refuse at its cap, where the
    /// spec gives a cap within its range and two or more such parts share
    /// it; `None` otherwise, where every part keeps its even share as
    /// before.
    pub fn counter(&self) -> Option<Counter> {
        // The probe that reads a model's parts builds it outside any cap.
        if self.probe_model_cap.is_some() {
            return None;
        }
        let cap = self.state_cap_given()?;
        if cap == 0 {
            return None;
        }
        let instances = self.decays().map_or(1, |d| d.len()).max(1) as u64;
        let takes = self.model.takes_model_max_state_bytes() && self.model_takes_cap();
        let models = takes
            && self.kind_refuses_at_cap()
            && crate::stream::model_holds_data_part(self).unwrap_or(false);
        let rings = if self.conformal_p_clocked() {
            self.conformal_p_ring_count()
        } else {
            0
        };
        let slots = self.clock_ring_count();
        let held = u64::from(self.holds_rows() && self.held_rows_part().is_none());
        // Each instance's clock-form feature KS rings.
        let ks = if self.feature_ks_clocked() {
            instances
        } else {
            0
        };
        let parts = if models { instances } else { 0 } + rings + slots + held + ks;
        if parts < 2 {
            return None;
        }
        let settings = self
            .settings_parts()
            .iter()
            .map(|&(_, b)| b)
            .fold(0, u64::saturating_add);
        // The parts on allotments keep the even share they had.
        let share = self.part_cap().unwrap_or(cap);
        let mut allotments = 0_u64;
        if takes && !models {
            allotments = allotments.saturating_add(share.saturating_mul(instances));
        }
        if self.emit_conformal_p && !self.conformal_p_clocked() {
            allotments = allotments.saturating_add(share);
        }
        let left = cap.saturating_sub(settings).saturating_sub(allotments);
        let empty = rings
            .saturating_mul(rheon_core::CONFORMAL_P_FIXED_BYTES)
            .saturating_add(self.clock_ring_fixed_bytes());
        let build = models.then(|| (left.saturating_sub(empty) / instances).max(1));
        Some(Counter {
            cap: left,
            models,
            build,
            settings,
            allotments,
            empty,
        })
    }

    /// The model instances' cap at run time: the counter's, where they are
    /// on it, else the cap they are built with
    /// ([`Self::model_state_cap`]).
    pub fn model_run_cap(&self) -> Option<u64> {
        match self.counter() {
            Some(c) if c.models => Some(c.cap),
            _ => self.model_state_cap(),
        }
    }

    /// [`Self::cap_share_words`] where the group has a counter: what comes
    /// off the top -- the settings' parts and the allotments -- and which
    /// parts hold the rest together.
    pub(super) fn counter_words(&self, cap: u64) -> Option<String> {
        let c = self.counter()?;
        let instances = self.decays().map_or(1, |d| d.len()).max(1) as u64;
        let plural = |n: u64| if n == 1 { "" } else { "s" };
        let mut top: Vec<String> = self
            .settings_parts()
            .iter()
            .map(|&(what, b)| format!("{what}'s {b} bytes"))
            .collect();
        let share = self.part_cap().unwrap_or(cap);
        if !c.models && self.model.takes_model_max_state_bytes() && self.model_takes_cap() {
            top.push(format!(
                "{instances} model instance{} of {share} bytes each",
                plural(instances)
            ));
        }
        if self.emit_conformal_p && !self.conformal_p_clocked() {
            top.push(format!("the conformal p-value rings' {share} bytes"));
        }
        let mut rest: Vec<String> = Vec::new();
        if c.models {
            rest.push(format!(
                "the {instances} model instance{}' rows",
                plural(instances)
            ));
        }
        if self.conformal_p_clocked() {
            rest.push("the conformal p-value rings".into());
        }
        if self.clock_ring_count() > 0 {
            rest.push(self.clock_rings_words().into());
        }
        if self.feature_ks_clocked() {
            rest.push("the feature KS rings".into());
        }
        if self.holds_rows() && self.held_rows_part().is_none() {
            rest.push("the rows held for their labels".into());
        }
        let and = |v: &[String]| match v.len() {
            0 => String::new(),
            1 => v[0].clone(),
            n => format!("{} and {}", v[..n - 1].join(", "), v[n - 1]),
        };
        let off = if top.is_empty() {
            String::new()
        } else {
            format!("{} come off the top, and ", and(&top))
        };
        let built = c.build.map_or_else(String::new, |b| {
            format!("; each model instance is built within {b} bytes")
        });
        Some(format!(
            "max_state_bytes of {cap} is the group's in all: {off}{} hold the rest, {} bytes,              together{built}",
            and(&rest),
            c.cap
        ))
    }

    /// How the model instances' cap at the call divides the group's: the
    /// share each holds, of how many, beside how many bytes the rest take.
    /// The instances alone divide what is left where they are on the
    /// counter; every part where the cap is split evenly.
    pub(super) fn model_share_terms(&self) -> Option<(u64, u64, u64)> {
        if let Some(c) = self.counter()
            && let Some(build) = c.build
        {
            let instances = self.decays().map_or(1, |d| d.len()).max(1) as u64;
            let rest = c
                .settings
                .saturating_add(c.allotments)
                .saturating_add(c.empty);
            return Some((build, instances, rest));
        }
        let part = self.part_cap()?;
        let settings = self
            .settings_parts()
            .iter()
            .map(|&(_, b)| b)
            .fold(0, u64::saturating_add);
        let shares = self
            .shared_parts()
            .iter()
            .map(|&(_, n)| n)
            .sum::<u64>()
            .max(1);
        Some((part, shares, settings))
    }
}
