//! `kalman`'s fixed-lag smoother on the spec: `smooth_lag`,
//! `emit_smoothed_se` and the bytes it may hold (`max_state_bytes`), and
//! their refusals.
//!
//! The smoother emits, on the row that completes a lag of `L` observations
//! of a target, the estimate of the coefficients at the observation `L`
//! before it given every row up to this one (`rheon_core::Kalman`'s
//! `kalman/smooth.rs` states the recursion). It is never fed back: every
//! prediction is the filter's. Its state is a ring of `L` slots a
//! covariance, each of `k²` numbers and more, so its size is known from the
//! settings and is held to `max_state_bytes` before a row is read, as every
//! model whose settings fix its state is.
//!
//! `smooth_span = Δ`, the smoother on the clock, emits each observation's
//! value once, on the first row of positive weight whose clock is at least
//! `Δ` past it, read before that row: the whole-prefix smoother over the
//! rows learned before then. A row may close none or many, so its fields are
//! lists on every row. Its ring holds the observations of the last `Δ`, a
//! number the data decides, so it is checked as it runs against
//! `max_state_bytes`: a warning past half of it, a refusal past it.

use super::{ModelKind, Spec};

/// The default bytes a group's smoother may hold, as every model's cap.
pub const SMOOTH_MAX_STATE_BYTES: u64 = rheon_core::DEFAULT_STATE_BYTES;

impl Spec {
    /// Fixed-lag smoother lag (`kalman`, `hmm` or `dynamic_factor`); `None`
    /// for no smoother.
    pub fn smooth_lag(&self) -> Option<usize> {
        match &self.model {
            ModelKind::Kalman {
                smooth_lag: Some(l),
                ..
            }
            | ModelKind::Hmm {
                smooth_lag: Some(l),
                ..
            } => Some(usize::try_from(*l).unwrap_or(usize::MAX)),
            ModelKind::DynamicFactor(f) => f.smooth_lag,
            _ => None,
        }
    }

    /// The smoother on the clock's span as written (`kalman` or `hmm`);
    /// `None` for none.
    pub fn smooth_span_raw(&self) -> Option<&crate::span::Span> {
        match &self.model {
            ModelKind::Kalman {
                smooth_span: Some(s),
                ..
            }
            | ModelKind::Hmm {
                smooth_span: Some(s),
                ..
            } => Some(s),
            _ => None,
        }
    }

    /// The smoother on the clock's span in clock units (`kalman` or
    /// `hmm`); `None` for none.
    pub fn smooth_span(&self) -> Option<f64> {
        self.smooth_span_raw().map(crate::span::Span::value)
    }

    /// The smoother on the clock's span in exact integer nanoseconds when
    /// given as a temporal duration; `None` otherwise.
    pub fn smooth_span_ns(&self) -> Option<i128> {
        self.smooth_span_raw().and_then(crate::span::Span::nanos)
    }

    /// `smooth_span - embargo` in exact integer nanoseconds when on a
    /// temporal clock; `None` otherwise.
    pub fn smooth_span_embargo_ns(&self) -> Option<i128> {
        let sp = self.smooth_span_ns()?;
        let emb = match &self.embargo {
            None => 0,
            Some(e) => match e.nanos() {
                Some(n) => n,
                None if e.value() == 0.0 => 0,
                None => return None,
            },
        };
        Some(sp.saturating_sub(emb))
    }

    /// Whether the spec has a fixed-lag smoother, of rows or of the clock.
    pub fn has_smoother(&self) -> bool {
        self.smooth_lag().is_some() || self.smooth_span().is_some()
    }

    /// Whether this spec is a `kalman` model with fixed-lag smoothing enabled.
    pub fn is_kalman_smoother(&self) -> bool {
        matches!(self.model, ModelKind::Kalman { .. }) && self.has_smoother()
    }

    /// Whether this spec's fixed-lag smoothed outputs are list-typed (one
    /// element per emitting released observation on that row, null when none
    /// emitted): true whenever `smooth_lag` is paired with delayed learning
    /// (`embargo`, `label_clock`, or a formula target), where one arriving row
    /// can release zero, one, or many held rows, and always under
    /// `smooth_span`, where one row can close zero, one, or many spans.
    pub fn smoothed_is_list(&self) -> bool {
        (self.smooth_lag().is_some() && self.learns_late().is_some())
            || self.smooth_span().is_some()
    }

    /// Number of list-typed `kalman` `smoothed_coef` slots per model instance:
    /// `m` under `smooth_span` (one per-target field `smoothed_coef_<t>`),
    /// `1` under `smooth_lag` with delayed learning (one shared `smoothed_coef`
    /// field), and `0` otherwise.
    pub fn smoothed_coef_list_slots(&self) -> usize {
        if !(self.is_kalman_smoother() && self.smoothed_is_list()) {
            return 0;
        }
        if self.smooth_span().is_some() {
            self.m()
        } else {
            1
        }
    }

    /// Number of list-typed `kalman` `smoothed_se_coef` slots per model
    /// instance.
    pub fn smoothed_se_list_slots(&self) -> usize {
        if self.emit_smoothed_se() {
            self.smoothed_coef_list_slots()
        } else {
            0
        }
    }

    /// Number of `hmm` smoothed state list slots per model instance (`k` for
    /// an `hmm` with `smooth_lag` under delayed learning, `0` otherwise).
    pub fn hmm_smoothed_list_slots(&self) -> usize {
        if !self.smoothed_is_list() {
            return 0;
        }
        match &self.model {
            ModelKind::Hmm { k, .. } => *k,
            _ => 0,
        }
    }

    /// Number of `smoothed_for` label slots per model instance (`m` for
    /// `kalman`, `1` for `hmm` and `dynamic_factor`, `0` otherwise).
    pub fn smoothed_for_slots(&self) -> usize {
        match &self.model {
            ModelKind::Kalman { .. } if self.has_smoother() => self.m(),
            ModelKind::Hmm { .. } if self.has_smoother() => 1,
            ModelKind::DynamicFactor(_) if self.has_smoother() => 1,
            _ => 0,
        }
    }

    /// Whether `kalman`'s smoother emits its standard errors.
    pub fn emit_smoothed_se(&self) -> bool {
        matches!(
            self.model,
            ModelKind::Kalman {
                emit_smoothed_se: true,
                ..
            }
        )
    }

    /// The bytes a group's smoothers take, one per instance, at most; 0
    /// without a smoother.
    pub fn smoother_bytes(&self) -> u64 {
        let Some(lag) = self.smooth_lag() else {
            return 0;
        };
        let one = match &self.model {
            ModelKind::Kalman {
                share_p,
                standardize,
                ..
            } => {
                let k = self.k() + usize::from(self.fit_intercept);
                rheon_core::Kalman::smoother_bytes(
                    k,
                    self.m(),
                    *share_p,
                    *standardize,
                    lag,
                    self.emit_smoothed_se(),
                )
            }
            ModelKind::Hmm { k, tvtp_coef, .. } => {
                rheon_core::Hmm::smoother_bytes(*k, lag, tvtp_coef.is_some())
            }
            _ => return 0,
        };
        let instances = self.decays().map_or(1, |d| d.len()) as u64;
        one.saturating_mul(instances)
    }

    /// The smoother's settings: a lag of at least 1, compatible covariance
    /// form, and the ring's bytes within `max_state_bytes`.
    pub(super) fn check_smoother(&self) -> Result<(), String> {
        let name = &self.name;
        if self.smooth_span().is_some() {
            return self.check_span_smoother();
        }
        if let ModelKind::Hmm { k, smooth_lag, .. } = &self.model {
            let Some(lag) = smooth_lag.filter(|&l| l > 0) else {
                return Ok(());
            };
            let mut no = rheon_core::Refusals::new();
            // Multi-instance check when a half-life grid runs more than one
            // instance (single-instance bounds are checked by `HmmCfg::validate`).
            let instances = self.decays().map_or(1, |d| d.len());
            if instances > 1 {
                // The group's cap, on the spec or in the model block, as
                // every check reads it (review 584, P3-5: the model block's
                // key alone was read here, so a cap on the spec never
                // reached a grid's smoother).
                let cap = self.state_cap();
                if cap > 0 {
                    let bytes = self.smoother_bytes();
                    if bytes > cap {
                        no.refuse(format!(
                            "spec {name:?}: smooth_lag = {lag} with n_components = {k} across \
                             {instances} instances holds {bytes} bytes a group, past \
                             max_state_bytes of {cap}. Shorten smooth_lag, or raise \
                             max_state_bytes."
                        ));
                    }
                }
            }
            return no.finish();
        }
        let ModelKind::Kalman {
            smooth_lag,
            emit_smoothed_se,
            max_state_bytes,
            covariance_form,
            ..
        } = &self.model
        else {
            return Ok(());
        };
        let mut no = rheon_core::Refusals::new();
        if *smooth_lag == Some(0) {
            no.refuse(format!(
                "spec {name:?}: smooth_lag must be at least 1 observation, but it is 0. Set it \
                 to the number of observations after a row to smooth it with, or leave it out \
                 for no smoother."
            ));
        }
        // The model instances' shares of a cap given, together: the
        // smoother's bytes are summed over them (review 584, X3-2).
        let cap_opt = self
            .model_state_cap()
            .map(|share| share.saturating_mul(self.decays().map_or(1, |d| d.len()) as u64));
        if smooth_lag.is_none() {
            for (key, set) in [
                ("emit_smoothed_se", *emit_smoothed_se),
                (
                    "max_state_bytes",
                    max_state_bytes.is_some()
                        || (self.max_state_bytes.is_some() && !self.has_diagnostic_state_cap()),
                ),
            ] {
                if set {
                    no.refuse(format!(
                        "spec {name:?}: {key} is set, but neither smooth_lag nor smooth_span is, \
                         and {key} is about the smoother alone. Set smooth_lag or smooth_span, or \
                         leave out {key}."
                    ));
                }
            }
            return no.finish();
        }
        if !covariance_form.is_covariance() {
            no.refuse(format!(
                "spec {name:?}: smooth_lag needs covariance_form=\"covariance\", but it is \
                 \"square_root\": the smoother reads the covariance itself, which the square \
                 root's form does not hold. Leave covariance_form at its default to smooth, \
                 or leave out smooth_lag."
            ));
        }
        let cap = cap_opt.unwrap_or(SMOOTH_MAX_STATE_BYTES);
        if cap == 0 {
            no.refuse(format!(
                "spec {name:?}: max_state_bytes must be above 0, but it is {cap}. Give the \
                 bytes a group's smoother may hold, or leave it out for 262144 (256 KB)."
            ));
        } else if let Some(lag) = smooth_lag.filter(|l| *l > 0) {
            let bytes = self.smoother_bytes();
            if bytes > cap {
                let k = self.k() + usize::from(self.fit_intercept);
                no.refuse(format!(
                    "spec {name:?}: smooth_lag = {lag} holds up to {bytes} bytes a group, past \
                     max_state_bytes of {cap}: {lag} slots of {k} coefficients' gains for each \
                     of the model's covariances and instances. Shorten smooth_lag, or raise \
                     max_state_bytes."
                ));
            }
        }
        no.finish()
    }
}

impl Spec {
    /// `smooth_span`'s settings: a positive span, not beside `smooth_lag`,
    /// a learning delay it can read the clock of and a span longer than
    /// it, and the covariance form the smoother reads.
    fn check_span_smoother(&self) -> Result<(), String> {
        let name = &self.name;
        let sp_raw = self.smooth_span_raw();
        let span = sp_raw.map_or(f64::NAN, crate::span::Span::value);
        let mut no = rheon_core::Refusals::new();
        if !(span > 0.0 && span.is_finite()) {
            let shown = sp_raw.map_or_else(|| span.to_string(), ToString::to_string);
            no.refuse(format!(
                "spec {name:?}: smooth_span must be a positive span of the clock, but it is \
                 {shown}. Set it to the span after a row to smooth it with, or leave it out for \
                 no smoother."
            ));
        }
        if self.smooth_lag().is_some() {
            no.refuse(format!(
                "spec {name:?}: smooth_lag and smooth_span are two smoothers, one counted in \
                 observations and one on the clock. Leave one of them out."
            ));
        }
        if let Some(why) = self.learns_late().filter(|w| *w != "embargo") {
            no.refuse(format!(
                "spec {name:?}: smooth_span is not built for {why}, whose labels come at times \
                 of their own, so a row's span can close before its label is learned. Use an \
                 embargo, or smooth_lag, or leave out smooth_span."
            ));
        }
        if let (Some(sp), Some(e)) = (sp_raw, &self.embargo) {
            let not_longer = match (sp.nanos(), e.nanos()) {
                (Some(sn), Some(en)) => sn <= en,
                _ => span.is_finite() && span <= e.value(),
            };
            if not_longer {
                no.refuse(format!(
                    "spec {name:?}: smooth_span = {sp} is no longer than embargo = {e}, so no row \
                     is learned inside a span before it closes and the smoother would read only \
                     the filter. Make smooth_span longer than the embargo, or leave it out."
                ));
            }
        }
        let instances = self.decays().map_or(1, |d| d.len()) as u64;
        let cap = self
            .model_state_cap()
            .map_or(SMOOTH_MAX_STATE_BYTES, |share| {
                share.saturating_mul(instances)
            });
        if cap == 0 {
            no.refuse(format!(
                "spec {name:?}: max_state_bytes must be above 0, but it is {cap}. Give the \
                 bytes a group's smoother may hold, or leave it out for 262144 (256 KB)."
            ));
        } else if let ModelKind::Kalman {
            share_p,
            standardize,
            ..
        } = &self.model
        {
            // One observation of every target, in every instance: a cap
            // below it could hold no span at all.
            let k = self.k() + usize::from(self.fit_intercept);
            let one = rheon_core::Kalman::smoother_bytes(
                k,
                self.m(),
                *share_p,
                *standardize,
                1,
                self.emit_smoothed_se(),
            )
            .saturating_add(24 * self.m() as u64)
            .saturating_mul(instances);
            if one > cap {
                no.refuse(format!(
                    "spec {name:?}: one observation of each target under smooth_span holds \
                     {one} bytes a group, past max_state_bytes of {cap}, so no span could be \
                     held. Raise max_state_bytes, or leave out smooth_span."
                ));
            }
        }
        if let ModelKind::Kalman {
            covariance_form, ..
        } = &self.model
            && !covariance_form.is_covariance()
        {
            no.refuse(format!(
                "spec {name:?}: smooth_span needs covariance_form=\"covariance\", but it is \
                 \"square_root\": the smoother reads the covariance itself, which the square \
                 root's form does not hold. Leave covariance_form at its default to smooth, or \
                 leave out smooth_span."
            ));
        }
        no.finish()
    }
}
