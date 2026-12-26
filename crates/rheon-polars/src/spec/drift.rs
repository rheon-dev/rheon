//! `drift_kind` and `drift_options`: which detector `emit_drift` keeps on
//! each slot's errors, and its settings (docs/PLAN.md task 508). Split from
//! `spec.rs` to keep it under the repository's file-size cap.
//!
//! `page_hinkley` (the default) and `cusum` read the shared `drift_delta` and
//! `drift_threshold`; the others take their own settings, by river's names,
//! in `drift_options`. Each setting given to a kind that does not read it is
//! refused, as every switch's knob is.

use rheon_core::{
    Adwin, AdwinCfg, AdwinRange, Cusum, DEFAULT_PAGE_HINKLEY_CAP, Ddm, DriftDetector, Eddm,
    ErrorRate, Kswin, KswinCfg, PageHinkley, Refusals,
};
use serde::{Deserialize, Serialize};

use super::{Num, Spec, num_label};

/// The detectors `drift_kind` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftKind {
    PageHinkley,
    Cusum,
    Adwin,
    Ddm,
    Eddm,
    Kswin,
}

impl DriftKind {
    /// Every kind's name, in the order the docs give them.
    pub const NAMES: [&'static str; 6] = ["page_hinkley", "cusum", "adwin", "ddm", "eddm", "kswin"];

    pub fn of(name: &str) -> Option<Self> {
        Some(match name {
            "page_hinkley" => Self::PageHinkley,
            "cusum" => Self::Cusum,
            "adwin" => Self::Adwin,
            "ddm" => Self::Ddm,
            "eddm" => Self::Eddm,
            "kswin" => Self::Kswin,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }

    /// Whether it reads `drift_delta` and `drift_threshold` and sums its
    /// excess over the clock.
    pub fn clocked(self) -> bool {
        matches!(self, Self::PageHinkley | Self::Cusum)
    }

    /// The `drift_options` keys it reads.
    pub fn options(self) -> &'static [&'static str] {
        match self {
            Self::PageHinkley => &["cap", "false_alarm_rate"],
            Self::Cusum => &["false_alarm_rate", "autocorr_adjust"],
            Self::Adwin => &[
                "delta",
                "false_alarm_rate",
                "scan_every_rows",
                "max_buckets",
                "min_window_length",
                "grace_period",
                "max_width",
                "restart",
                "max_state_bytes",
                "range",
            ],
            Self::Ddm => &[
                "error_above",
                "error_above_sigma",
                "warm_start",
                "drift_sigmas",
            ],
            Self::Eddm => &["error_above", "error_above_sigma", "warm_start", "beta"],
            Self::Kswin => &[
                "alpha",
                "false_alarm_rate",
                "min_effect_size",
                "window_rows",
                "stat_size",
                "seed",
                "restart",
                "max_state_bytes",
            ],
        }
    }
}

/// `drift_options`: per-detector settings (and `false_alarm_rate`, the shared
/// per-row Gaussian target false-alarm rate) in a single map. Non-clocked
/// detectors keep river's names except where one of river's collides with a
/// top-level spec word: river's `clock` is `scan_every_rows`, KSWIN's
/// `window_size` is `window_rows`, and DDM's `drift_threshold` is
/// `drift_sigmas`. River's three spellings are refused naming the new one. A
/// key the spec's `drift_kind` does not read is refused. Written only where
/// given.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriftOptions {
    /// Page-Hinkley's Huber increment cap: each standardized error is censored
    /// to `min(|r| / sigma, cap)`, bounding one outlier's leverage. Positive
    /// finite number, or `inf` for the uncapped form. Default 4.0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap: Option<Num>,
    /// Shared per-row Gaussian false-alarm target in `(0, 1)`: derives
    /// `drift_threshold` for Page-Hinkley and CUSUM, sets `alpha` for KSWIN,
    /// and sets `delta` for ADWIN. Cannot be combined with the concrete
    /// parameter it replaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub false_alarm_rate: Option<f64>,
    /// ADWIN's confidence, in `(0, 1)`. Default 0.002.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// ADWIN's rows between scans of its window, at least 1, river's `clock`.
    /// Default 32.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scan_every_rows: Option<u64>,
    /// ADWIN's buckets a level, from 1 to 64. Default 5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_buckets: Option<u64>,
    /// ADWIN's fewest rows in either part of a split, at least 1. Default 5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_window_length: Option<u64>,
    /// ADWIN's rows before its first scan. Default 10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<u64>,
    /// ADWIN's most rows, at least 1. Default 1,000,000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_width: Option<u64>,
    /// ADWIN's range `R` in its bound: a positive number in the residuals'
    /// units (river's is 1), or `"window"`, the range the window holds, the
    /// default, the same in any unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<RangeOption>,
    /// ADWIN's and KSWIN's choice after a flag: start again empty (`true`,
    /// the default) or keep what the flag left.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart: Option<bool>,
    /// The bytes ADWIN's or KSWIN's detectors may hold in a group, every slot
    /// together; above 0 and at most the run's max_total_bytes. Default 256 KB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// DDM's and EDDM's error: a residual whose size is past this, in the
    /// target's units. This or `error_above_sigma` is required.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_above: Option<f64>,
    /// DDM's and EDDM's error in multiples of the slot's scale: a residual
    /// whose `|resid| / sigma` is past this, the same in any unit, as
    /// Page-Hinkley and CUSUM read it; a row without a scale is unread.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_above_sigma: Option<f64>,
    /// DDM's and EDDM's rows before a flag. Default 30.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_start: Option<u64>,
    /// DDM's standard deviations past the best rate that flag, river's
    /// `drift_threshold`. Default 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_sigmas: Option<f64>,
    /// EDDM's ratio to the largest `p' + 2s'` under which it flags, in
    /// `(0, 1]`. Default 0.9.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    /// CUSUM's AR(1) long-run variance scaling: scales standardized residuals
    /// by `1 / sqrt((1 + rho_pos) / (1 - rho_pos))` using an EW lag-1
    /// autocorrelation estimate clipped at 0 from below. Default `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub autocorr_adjust: Option<bool>,
    /// KSWIN's test level, in `(0, 1)`. Default 0.0001.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// KSWIN's minimum detectable two-sample KS distance `D` in `(0, 1)`, used
    /// to derive `stat_size = ceil(ln(2 / alpha) / D^2)` (clamped >= 2) and
    /// `window_rows = 3 * stat_size` when `stat_size` is not given. Default
    /// 0.32 (a doubled-SD shift). Cannot be combined with explicit `stat_size`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_effect_size: Option<f64>,
    /// KSWIN's ring of rows, at least twice `stat_size`, river's
    /// `window_size`. Default `3 * stat_size` (291 at `alpha = 1e-4, D = 0.32`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_rows: Option<u64>,
    /// KSWIN's rows a sample, at least 1. Default derived from `alpha` and
    /// `min_effect_size` (97 at `alpha = 1e-4, D = 0.32`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stat_size: Option<u64>,
    /// KSWIN's draw's seed. Default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// River's `clock`, read only to be refused naming `scan_every_rows`;
    /// never written.
    #[serde(default, rename = "clock", skip_serializing)]
    pub river_clock: Option<serde_json::Value>,
    /// River's `window_size`, read only to be refused naming
    /// `window_rows`; never written.
    #[serde(default, rename = "window_size", skip_serializing)]
    pub river_window_size: Option<serde_json::Value>,
    /// River's `drift_threshold`, read only to be refused naming
    /// `drift_sigmas`; never written.
    #[serde(default, rename = "drift_threshold", skip_serializing)]
    pub river_drift_threshold: Option<serde_json::Value>,
}

/// `drift_options`' `range`: a number, or the name `"window"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RangeOption {
    Fixed(f64),
    Named(String),
}

/// The default cap on a group's ADWIN or KSWIN detectors, every slot
/// together: the per-group 256 KB every bounded state is held to.
/// DDM's and EDDM's rows before a detection may be read, river's default.
pub(crate) const WARM_START: u64 = 30;
/// DDM's drift level in standard deviations, river's default.
pub(crate) const DDM_SIGMAS: f64 = 3.0;
/// EDDM's drift ratio, river's default.
pub(crate) const EDDM_BETA: f64 = 0.9;

pub const DRIFT_MAX_STATE_BYTES: u64 = rheon_core::DEFAULT_STATE_BYTES;

impl DriftOptions {
    /// River's three spellings, read from a state file written before the
    /// spec took its own names, moved to them: a saved state loads as it
    /// was, where a new spec that spells them river's way is refused
    /// ([`Spec::check_drift_kind`]).
    pub(crate) fn migrate_river_names(&mut self) {
        if let Some(v) = self.river_clock.take() {
            self.scan_every_rows = self.scan_every_rows.or(v.as_u64());
        }
        if let Some(v) = self.river_window_size.take() {
            self.window_rows = self.window_rows.or(v.as_u64());
        }
        if let Some(v) = self.river_drift_threshold.take() {
            self.drift_sigmas = self.drift_sigmas.or(v.as_f64());
        }
    }

    /// The keys given, by name.
    fn given(&self) -> Vec<&'static str> {
        [
            ("cap", self.cap.is_some()),
            ("false_alarm_rate", self.false_alarm_rate.is_some()),
            ("delta", self.delta.is_some()),
            ("scan_every_rows", self.scan_every_rows.is_some()),
            ("max_buckets", self.max_buckets.is_some()),
            ("min_window_length", self.min_window_length.is_some()),
            ("grace_period", self.grace_period.is_some()),
            ("max_width", self.max_width.is_some()),
            ("range", self.range.is_some()),
            ("restart", self.restart.is_some()),
            ("max_state_bytes", self.max_state_bytes.is_some()),
            ("error_above", self.error_above.is_some()),
            ("error_above_sigma", self.error_above_sigma.is_some()),
            ("warm_start", self.warm_start.is_some()),
            ("drift_sigmas", self.drift_sigmas.is_some()),
            ("beta", self.beta.is_some()),
            ("autocorr_adjust", self.autocorr_adjust.is_some()),
            ("alpha", self.alpha.is_some()),
            ("min_effect_size", self.min_effect_size.is_some()),
            ("window_rows", self.window_rows.is_some()),
            ("stat_size", self.stat_size.is_some()),
            ("seed", self.seed.is_some()),
        ]
        .into_iter()
        .filter(|(_, on)| *on)
        .map(|(k, _)| k)
        .collect()
    }

    /// What counts as an error: `error_above`, else `error_above_sigma`
    /// (read in multiples of the scale), infinity for a kind that counts
    /// none.
    fn error_cut(&self) -> f64 {
        self.error_above
            .or(self.error_above_sigma)
            .unwrap_or(f64::INFINITY)
    }

    fn adwin(&self) -> AdwinCfg {
        let d = AdwinCfg::default();
        AdwinCfg {
            delta: self.delta.or(self.false_alarm_rate).unwrap_or(d.delta),
            clock: self.scan_every_rows.unwrap_or(d.clock),
            max_buckets: self
                .max_buckets
                .map_or(d.max_buckets, |m| usize::try_from(m).unwrap_or(usize::MAX)),
            min_window_length: self.min_window_length.unwrap_or(d.min_window_length),
            grace_period: self.grace_period.unwrap_or(d.grace_period),
            max_width: self.max_width.unwrap_or(d.max_width),
            restart: self.restart.unwrap_or(d.restart),
            range: match &self.range {
                None => d.range,
                Some(RangeOption::Fixed(r)) => AdwinRange::Fixed(*r),
                Some(RangeOption::Named(_)) => AdwinRange::Window,
            },
        }
    }

    pub(super) fn kswin(&self) -> KswinCfg {
        let d = KswinCfg::default();
        let alpha = self.alpha.or(self.false_alarm_rate).unwrap_or(d.alpha);
        let eff_d = self
            .min_effect_size
            .unwrap_or(rheon_core::DEFAULT_KSWIN_MIN_EFFECT_SIZE);
        let derived_r = rheon_core::kswin_stat_size(alpha, eff_d);
        let (stat_size, window_size) = match (self.stat_size, self.window_rows) {
            (Some(r), Some(w)) => (
                usize::try_from(r).unwrap_or(usize::MAX),
                usize::try_from(w).unwrap_or(usize::MAX),
            ),
            (Some(r), None) => {
                let r = usize::try_from(r).unwrap_or(usize::MAX);
                (r, rheon_core::kswin_window_size(r))
            }
            (None, Some(w)) => {
                let w = usize::try_from(w).unwrap_or(usize::MAX);
                let r = if self.min_effect_size.is_some() {
                    derived_r
                } else {
                    derived_r.min((w / 3).max(1))
                };
                (r, w)
            }
            (None, None) => (derived_r, rheon_core::kswin_window_size(derived_r)),
        };
        KswinCfg {
            alpha,
            window_size,
            stat_size,
            seed: self.seed.unwrap_or(d.seed),
            restart: self.restart.unwrap_or(d.restart),
        }
    }
}

impl Spec {
    /// The detector `emit_drift` keeps: `drift_kind`, `page_hinkley` unless
    /// set. `None` for a name no kind has, which [`Spec::validate`] refuses.
    pub fn drift_kind_or_default(&self) -> Option<DriftKind> {
        self.drift_kind
            .as_deref()
            .or_else(|| self.pins().and_then(|p| p.drift_kind.as_deref()))
            .map_or(Some(DriftKind::PageHinkley), DriftKind::of)
    }

    /// Page-Hinkley's Huber increment cap: given in `drift_options`, else
    /// pinned, else the code's default (`4.0`).
    pub fn drift_cap_or_default(&self) -> f64 {
        self.drift_options
            .as_ref()
            .and_then(|o| o.cap)
            .or_else(|| {
                self.pins()
                    .and_then(|p| p.drift_options.as_ref())
                    .and_then(|o| o.cap)
            })
            .map_or_else(
                || super::pinned::code("drift_cap", DEFAULT_PAGE_HINKLEY_CAP),
                |n| n.0,
            )
    }

    /// The settings given, each left out taken from the pins
    /// (`spec/pinned.rs`).
    fn drift_options_or_default(&self) -> DriftOptions {
        let mut o = self.drift_options.clone().unwrap_or_default();
        if let Some(p) = self.pins().and_then(|p| p.drift_options.as_ref()) {
            super::pinned::merge_options(&mut o, p);
        }
        o
    }

    /// One slot's detector, fresh, as the spec sets it; `None` without
    /// `emit_drift`. A spec [`Spec::validate`] passed.
    pub fn drift_detector(&self) -> Option<DriftDetector> {
        if !self.emit_drift {
            return None;
        }
        let o = self.drift_options_or_default();
        let (delta, threshold) = (
            self.drift_delta_or_default(),
            self.drift_threshold_or_default(),
        );
        Some(match self.drift_kind_or_default()? {
            DriftKind::PageHinkley => DriftDetector::PageHinkley(PageHinkley::with_cap(
                delta,
                threshold,
                self.drift_cap_or_default(),
            )),
            DriftKind::Cusum => DriftDetector::Cusum(Cusum::with_autocorr_adjust(
                delta,
                threshold,
                o.autocorr_adjust.unwrap_or(true),
            )),
            DriftKind::Adwin => DriftDetector::Adwin(Adwin::new(o.adwin())),
            DriftKind::Kswin => DriftDetector::Kswin(Kswin::new(o.kswin())),
            DriftKind::Ddm => DriftDetector::Ddm(ErrorRate {
                error_above: o.error_cut(),
                detector: Ddm::new(
                    o.warm_start.unwrap_or(WARM_START),
                    o.drift_sigmas.unwrap_or(DDM_SIGMAS),
                ),
                in_sigma: o.error_above_sigma.is_some(),
            }),
            DriftKind::Eddm => DriftDetector::Eddm(ErrorRate {
                error_above: o.error_cut(),
                detector: Eddm::new(
                    o.warm_start.unwrap_or(WARM_START),
                    o.beta.unwrap_or(EDDM_BETA),
                ),
                in_sigma: o.error_above_sigma.is_some(),
            }),
        })
    }

    /// The bytes one slot's detector may hold, at most: ADWIN's at its
    /// `max_width`, KSWIN's ring; the rest a few numbers.
    pub fn drift_slot_bytes(&self) -> u64 {
        let o = self.drift_options_or_default();
        match self.drift_kind_or_default() {
            Some(DriftKind::Adwin) => {
                let c = o.adwin();
                Adwin::state_bytes_with(
                    c.max_width,
                    c.max_buckets,
                    matches!(c.range, AdwinRange::Window),
                )
            }
            Some(DriftKind::Kswin) => Kswin::state_bytes(o.kswin().window_size),
            _ => 72,
        }
    }

    /// `drift_kind` and `drift_options`, each problem added to `no`. The
    /// shared knobs' checks stay with the rest of `emit_drift`'s.
    pub(super) fn check_drift_kind(&self, no: &mut Refusals) {
        let name = &self.name;
        let kind = match self.drift_kind.as_deref() {
            None => DriftKind::PageHinkley,
            Some(k) => match DriftKind::of(k) {
                Some(kind) => kind,
                None => {
                    no.refuse(super::spec_words_refusal(
                        name,
                        "drift_kind",
                        &DriftKind::NAMES,
                        k,
                    ));
                    return;
                }
            },
        };
        if !self.emit_drift {
            return;
        }
        if !kind.clocked() {
            for (key, set) in [
                ("drift_delta", self.drift_delta.is_some()),
                ("drift_threshold", self.drift_threshold.is_some()),
            ] {
                if set {
                    no.refuse(format!(
                        "spec {name:?}: {key} applies to drift_kind \"page_hinkley\" and \
                         \"cusum\", but drift_kind is {:?}, whose settings are in \
                         drift_options. Leave out {key}, and give the detector's own settings \
                         in drift_options.",
                        kind.name()
                    ));
                }
            }
        }
        let explicit = self.drift_options.as_ref();
        let o = self.drift_options_or_default();
        for (river, ours, given) in [
            ("clock", "scan_every_rows", o.river_clock.is_some()),
            ("window_size", "window_rows", o.river_window_size.is_some()),
            (
                "drift_threshold",
                "drift_sigmas",
                o.river_drift_threshold.is_some(),
            ),
        ] {
            if given {
                no.refuse(format!(
                    "spec {name:?}: drift_options' {river} is river's name, which the spec uses \
                     for another thing; here it is {ours}. Give {ours} in its place."
                ));
            }
        }
        let foreign: Vec<&str> = explicit
            .map(DriftOptions::given)
            .unwrap_or_default()
            .into_iter()
            .filter(|k| !kind.options().contains(k))
            .collect();
        if !foreign.is_empty() {
            if foreign.as_slice() == ["false_alarm_rate"]
                && matches!(kind, DriftKind::Ddm | DriftKind::Eddm)
            {
                let knob = if kind == DriftKind::Ddm {
                    "drift_sigmas"
                } else {
                    "beta"
                };
                no.refuse(format!(
                    "spec {name:?}: drift_options' false_alarm_rate does not apply to drift_kind \
                     {:?}, which counts errors without a per-row false-alarm rate. Leave out \
                     false_alarm_rate, and tune {knob} instead.",
                    kind.name()
                ));
            } else {
                let reads = if kind.options().is_empty() {
                    format!(
                        "{:?} reads none, taking drift_delta and drift_threshold instead",
                        kind.name()
                    )
                } else {
                    format!("{:?} reads {}", kind.name(), kind.options().join(", "))
                };
                no.refuse(format!(
                    "spec {name:?}: drift_options gives {}, which drift_kind {:?} does not read: \
                     {reads}. Leave out {}.",
                    foreign.join(", "),
                    kind.name(),
                    if foreign.len() == 1 {
                        "that key"
                    } else {
                        "those keys"
                    }
                ));
            }
        }
        let at_least = |no: &mut Refusals, key: &str, v: Option<u64>, least: u64, what: &str| {
            if let Some(v) = v.filter(|v| *v < least) {
                no.refuse(format!(
                    "spec {name:?}: drift_options' {key} must be at least {least}, but it is \
                     {v}. Set {key} to {what}."
                ));
            }
        };
        let open_unit = |no: &mut Refusals, key: &str, v: Option<f64>, what: &str| {
            if let Some(v) = v.filter(|v| !(*v > 0.0 && *v < 1.0)) {
                no.refuse(format!(
                    "spec {name:?}: drift_options' {key} must be above 0 and below 1, but it \
                     is {}. Set {key} to {what}.",
                    num_label(v)
                ));
            }
        };
        let explicit_far = explicit.and_then(|e| e.false_alarm_rate);
        if kind.options().contains(&"false_alarm_rate") {
            open_unit(
                no,
                "false_alarm_rate",
                explicit_far,
                "a per-row target false-alarm rate, such as 0.0001",
            );
        }
        match kind {
            DriftKind::PageHinkley => {
                if let Some(v) = o.cap.map(|n| n.0).filter(|v| v.is_nan() || *v <= 0.0) {
                    no.refuse(format!(
                        "spec {name:?}: drift_options' cap must be above 0 (finite or inf), but \
                         it is {}. Set cap to the upper bound on each standardized error, such \
                         as 4, or inf for uncapped.",
                        num_label(v)
                    ));
                }
                if let Some(far) = explicit_far {
                    if self.drift_threshold.is_some() {
                        no.refuse(format!(
                            "spec {name:?}: drift_options' false_alarm_rate cannot be set \
                             alongside drift_threshold, since false_alarm_rate derives the \
                             threshold. Leave out one of them."
                        ));
                    }
                    if self.clock.is_some() {
                        no.refuse(format!(
                            "spec {name:?}: drift_options' false_alarm_rate applies only without \
                             a clock column, because a clock column integrates excess in clock \
                             units rather than per row. Leave out false_alarm_rate, and set \
                             drift_threshold in clock units."
                        ));
                    } else if self.drift_threshold.is_none() && far > 0.0 && far < 1.0 {
                        let delta = self.drift_delta_or_default();
                        let cap = self.drift_cap_or_default();
                        if delta.is_finite() && delta >= 0.0 && !cap.is_nan() && cap > 0.0 {
                            if delta == 0.0 {
                                no.refuse(format!(
                                    "spec {name:?}: drift_options' false_alarm_rate needs a \
                                     positive drift_delta, but drift_delta is 0. Raise \
                                     drift_delta above 0, or set drift_threshold directly."
                                ));
                            } else if cap.is_finite()
                                && cap <= rheon_core::page_hinkley_capped_mean(cap) + delta
                            {
                                no.refuse(format!(
                                    "spec {name:?}: drift_options' false_alarm_rate has no \
                                     finite threshold when cap ({}) is not above the expected \
                                     capped error plus drift_delta ({}). Raise cap, lower \
                                     drift_delta, or set drift_threshold directly.",
                                    num_label(cap),
                                    num_label(delta)
                                ));
                            } else if rheon_core::page_hinkley_threshold(far, delta, cap).is_none()
                            {
                                no.refuse(format!(
                                    "spec {name:?}: drift_options' false_alarm_rate ({}) is too \
                                     large to yield a positive threshold. Lower \
                                     false_alarm_rate, or set drift_threshold directly.",
                                    num_label(far)
                                ));
                            }
                        }
                    }
                }
            }
            DriftKind::Cusum => {
                if let Some(far) = explicit_far {
                    if self.drift_threshold.is_some() {
                        no.refuse(format!(
                            "spec {name:?}: drift_options' false_alarm_rate cannot be set \
                             alongside drift_threshold, since false_alarm_rate derives the \
                             threshold. Leave out one of them."
                        ));
                    }
                    if self.clock.is_some() {
                        no.refuse(format!(
                            "spec {name:?}: drift_options' false_alarm_rate applies only without \
                             a clock column, because a clock column integrates excess in clock \
                             units rather than per row. Leave out false_alarm_rate, and set \
                             drift_threshold in clock units."
                        ));
                    } else if self.drift_threshold.is_none() && far > 0.0 && far < 1.0 {
                        let delta = self.drift_delta_or_default();
                        if delta.is_finite()
                            && delta >= 0.0
                            && rheon_core::cusum_threshold(far, delta).is_none()
                        {
                            no.refuse(format!(
                                "spec {name:?}: drift_options' false_alarm_rate ({}) is too \
                                 large to yield a positive threshold. Lower false_alarm_rate, or \
                                 set drift_threshold directly.",
                                num_label(far)
                            ));
                        }
                    }
                }
            }
            DriftKind::Adwin => {
                if explicit_far.is_some() && explicit.and_then(|e| e.delta).is_some() {
                    no.refuse(format!(
                        "spec {name:?}: drift_options sets both false_alarm_rate and delta, \
                         which control the same cut confidence. Leave one out."
                    ));
                }
                open_unit(
                    no,
                    "delta",
                    explicit.and_then(|e| e.delta),
                    "the confidence of a cut, such as 0.002",
                );
                at_least(
                    no,
                    "scan_every_rows",
                    o.scan_every_rows,
                    1,
                    "the rows between two scans, such as 32",
                );
                at_least(
                    no,
                    "max_buckets",
                    o.max_buckets,
                    1,
                    "the buckets a level holds, such as 5",
                );
                if let Some(m) = o.max_buckets.filter(|m| *m > 64) {
                    no.refuse(format!(
                        "spec {name:?}: drift_options' max_buckets must be at most 64, but it \
                         is {m}: each level of the window holds that many buckets, and past \
                         64 a level is too long a list to stay a summary. Set max_buckets \
                         to 64 or fewer, such as 5."
                    ));
                }
                at_least(
                    no,
                    "min_window_length",
                    o.min_window_length,
                    1,
                    "the fewest rows a part of a split holds, such as 5",
                );
                at_least(
                    no,
                    "max_width",
                    o.max_width,
                    1,
                    "the most rows the window holds, such as 1000000",
                );
                match &o.range {
                    Some(RangeOption::Fixed(r)) if !(r.is_finite() && *r > 0.0) => {
                        no.refuse(format!(
                            "spec {name:?}: drift_options' range must be a finite number above \
                             0 or \"window\", but it is {}. Set range to the range the \
                             residuals' sizes lie in, in the target's units (1 is river's), or \
                             to \"window\" for the range the window holds (the default), which \
                             makes the test the same in any unit.",
                            num_label(*r)
                        ));
                    }
                    Some(RangeOption::Named(n)) if n != "window" => {
                        no.refuse(format!(
                            "spec {name:?}: drift_options' range must be a finite number above \
                             0 or \"window\", but it is {n:?}. Set range to a number in the \
                             target's units, or to \"window\"."
                        ));
                    }
                    _ => {}
                }
            }
            DriftKind::Kswin => {
                if explicit_far.is_some() && explicit.and_then(|e| e.alpha).is_some() {
                    no.refuse(format!(
                        "spec {name:?}: drift_options sets both false_alarm_rate and alpha, \
                         which control the same test level. Leave one out."
                    ));
                }
                if explicit.and_then(|e| e.min_effect_size).is_some()
                    && explicit.and_then(|e| e.stat_size).is_some()
                {
                    no.refuse(format!(
                        "spec {name:?}: drift_options sets both min_effect_size and stat_size, \
                         since min_effect_size derives stat_size from the test level. Leave one \
                         out."
                    ));
                }
                open_unit(
                    no,
                    "alpha",
                    explicit.and_then(|e| e.alpha),
                    "the test's level, such as 0.0001",
                );
                open_unit(
                    no,
                    "min_effect_size",
                    explicit.and_then(|e| e.min_effect_size),
                    "the smallest two-sample KS distance to resolve, such as 0.32",
                );
                let c = o.kswin();
                at_least(
                    no,
                    "stat_size",
                    o.stat_size,
                    1,
                    "the rows each sample holds, such as 30",
                );
                if c.stat_size >= 1 && c.window_size / 2 < c.stat_size {
                    no.refuse(format!(
                        "spec {name:?}: drift_options' window_rows must be at least twice \
                         stat_size ({}), but it is {}: each test draws stat_size rows from the \
                         older window_rows - stat_size. Raise window_rows, or lower stat_size.",
                        u128::from(c.stat_size as u64) * 2,
                        c.window_size
                    ));
                }
            }
            DriftKind::Ddm | DriftKind::Eddm => {
                match (o.error_above, o.error_above_sigma) {
                    (None, None) => no.refuse(format!(
                        "spec {name:?}: drift_kind {:?} counts errors, so drift_options must \
                         say what an error is, but neither error_above nor error_above_sigma is \
                         set. Set error_above to the size of residual past which a row is an \
                         error, in the target's units (0.5 for a probability of a 0/1 target, \
                         which makes an error a misclassification), or error_above_sigma to \
                         that size in multiples of the residuals' scale, such as 3.",
                        kind.name()
                    )),
                    (Some(_), Some(_)) => no.refuse(format!(
                        "spec {name:?}: drift_options sets both error_above and \
                         error_above_sigma, two ways to say what an error is. Leave one out."
                    )),
                    (Some(v), None) if !(v.is_finite() && v >= 0.0) => no.refuse(format!(
                        "spec {name:?}: drift_options' error_above must be finite and at least \
                         0, but it is {}. Set error_above to the size of residual past which a \
                         row is an error, in the target's units.",
                        num_label(v)
                    )),
                    (None, Some(v)) if !(v.is_finite() && v >= 0.0) => no.refuse(format!(
                        "spec {name:?}: drift_options' error_above_sigma must be finite and at \
                         least 0, but it is {}. Set error_above_sigma to the residual's size \
                         past which a row is an error, in multiples of the residuals' scale.",
                        num_label(v)
                    )),
                    _ => {}
                }
                if let Some(v) = o.drift_sigmas.filter(|v| !(v.is_finite() && *v > 1.0)) {
                    no.refuse(format!(
                        "spec {name:?}: drift_options' drift_sigmas must be finite and above \
                         1, but it is {}: at 1 or under, the row that sets the best error rate \
                         is already past it, so a stream that never changes flags once a \
                         warm_start. Set drift_sigmas to the standard deviations past the \
                         best error rate that flag a drift, such as 3.",
                        num_label(v)
                    ));
                }
                if let Some(v) = o.beta.filter(|v| !(*v > 0.0 && *v <= 1.0)) {
                    no.refuse(format!(
                        "spec {name:?}: drift_options' beta must be above 0 and at most 1, but \
                         it is {}. Set beta to the ratio under which a drift is flagged, such \
                         as 0.9.",
                        num_label(v)
                    ));
                }
            }
        }
        if matches!(kind, DriftKind::Adwin | DriftKind::Kswin) {
            self.check_drift_bytes(no, &o);
        }
    }

    /// ADWIN's or KSWIN's detectors, every slot of a group, against
    /// `max_state_bytes`: known here from the settings, so a group is never
    /// refused as it runs.
    fn check_drift_bytes(&self, no: &mut Refusals, o: &DriftOptions) {
        let name = &self.name;
        let cap = o.max_state_bytes.unwrap_or(DRIFT_MAX_STATE_BYTES);
        if cap == 0 {
            no.refuse(format!(
                "spec {name:?}: drift_options' max_state_bytes must be above 0, but it is \
                 {cap}. Give the bytes a group's drift detectors may hold, or leave it out \
                 for 256 KB."
            ));
            return;
        }
        let Ok(decays) = self.decays() else {
            return;
        };
        let slots = (decays.len() * self.targets.len() * crate::stream::combos(self).len()) as u64;
        let each = self.drift_slot_bytes();
        let bytes = slots.saturating_mul(each);
        if bytes > cap {
            let (what, lower) = match self.drift_kind_or_default() {
                Some(DriftKind::Adwin) => ("ADWIN's window at its max_width", "max_width"),
                _ => ("KSWIN's ring of window_rows rows", "window_rows"),
            };
            no.refuse(format!(
                "spec {name:?}: the drift detectors would hold up to {bytes} bytes in each \
                 group, past max_state_bytes of {cap}: {each} bytes for {what}, on each of \
                 {slots} slots. Lower {lower}, or raise max_state_bytes in drift_options."
            ));
        }
    }
}

#[cfg(test)]
#[path = "drift_pins_tests.rs"]
mod pins_tests;
