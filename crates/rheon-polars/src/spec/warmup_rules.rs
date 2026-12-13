//! Two keywords and the defaults they head: `error_inflation_form`, the
//! noise gate's statistic and the warm-up rule that goes with it, and
//! `selection_half_life`, the memory `emit_selected` and `emit_averaged`
//! rank a grid's slots on; with `max_error_inflation`'s and `average_eta`'s
//! defaults, which read them. Split from `spec.rs` to keep it under the
//! repository's file-size cap.

use rheon_core::{Decay, InflationForm, Refusals};
use serde::{Deserialize, Serialize};

use super::{ArLags, ModelKind, Spec};
use crate::span::Span;

/// The words `error_inflation_form` takes, the default first.
pub const ERROR_INFLATION_FORMS: [&str; 2] = ["bound", "in_sample"];

/// `selection_half_life`: a span of the clock, or `"own"`, each slot's own
/// `sigma` at its own decay.
#[derive(Debug, Clone, PartialEq)]
pub enum SelectionMemory {
    /// Each slot ranked on its own `sigma`.
    Own,
    /// One memory for every slot.
    Span(Span),
}

impl SelectionMemory {
    /// The span, where one is given.
    pub fn span(&self) -> Option<&Span> {
        match self {
            Self::Own => None,
            Self::Span(s) => Some(s),
        }
    }
}

impl Serialize for SelectionMemory {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Own => s.serialize_str("own"),
            Self::Span(span) => span.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for SelectionMemory {
    /// A span as [`Span`] reads one, or the word `"own"`.
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = SelectionMemory;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("selection_half_life as a span of the clock, or \"own\"")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<SelectionMemory, E> {
                Ok(SelectionMemory::Span(Span::Units(v)))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<SelectionMemory, E> {
                Ok(SelectionMemory::Span(Span::Units(v as f64)))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<SelectionMemory, E> {
                Ok(SelectionMemory::Span(Span::Units(v as f64)))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<SelectionMemory, E> {
                use serde::de::IntoDeserializer;
                if v == "own" {
                    return Ok(SelectionMemory::Own);
                }
                let d: serde::de::value::StrDeserializer<'_, E> = v.into_deserializer();
                Span::deserialize(d)
                    .map(SelectionMemory::Span)
                    .map_err(|e| E::custom(format!("{e} Or use the word \"own\".")))
            }
        }
        d.deserialize_any(V)
    }
}

impl Spec {
    /// Whether a held row's record keeps each slot's `sigma` deflator
    /// beside its prediction: a model with residuals that reads the bound,
    /// whose spread folds each residual over the deflator of the state it
    /// was scored at.
    pub(crate) fn holds_spread_deflator(&self) -> bool {
        self.reads_inflation_form()
            && self.inflation_form().is_bound()
            && !self.model.predicts_no_target()
    }

    /// Whether the model's noise gate and warm-up read
    /// `error_inflation_form`: the least-squares fits whose gate is on by
    /// default.
    pub fn reads_inflation_form(&self) -> bool {
        matches!(
            self.model,
            ModelKind::EwRidge { .. }
                | ModelKind::Ar { .. }
                | ModelKind::VectorAr(_)
                | ModelKind::Hawkes { .. }
        )
    }

    /// The parameters per target equation that the noise gate counts:
    /// `k + fit_intercept` for linear regressions, adding lags for `ar`
    /// (`k + lags.len() + fit_intercept`) and `vector_ar`
    /// (`k + m * lags + fit_intercept`), and `1 + m * kernels` for `hawkes`
    /// (base rate plus one kernel per node and decay).
    pub fn gate_params(&self) -> usize {
        match &self.model {
            ModelKind::Ar { lags, .. } => {
                let n_lags = match lags {
                    ArLags::Order(p) => *p,
                    ArLags::List(l) => l.len(),
                };
                self.k() + n_lags + usize::from(self.fit_intercept)
            }
            ModelKind::VectorAr(v) => {
                self.k() + self.m() * v.lags + usize::from(self.fit_intercept)
            }
            ModelKind::Hawkes {
                kernel_decays,
                kernel_half_lives,
                ..
            } => {
                let u = match (kernel_decays, kernel_half_lives) {
                    (Some(b), _) => b.len(),
                    (None, Some(h)) => h.spans().len(),
                    (None, None) => 0,
                };
                1 + self.m() * u
            }
            _ => self.k() + usize::from(self.fit_intercept),
        }
    }

    /// The form a new stream's models read: `bound` unless set.
    pub fn inflation_form(&self) -> InflationForm {
        match self.error_inflation_form.as_deref() {
            Some("in_sample") => InflationForm::InSample,
            _ => InflationForm::Bound,
        }
    }

    /// The noise gate: on `ewridge`, `ar`, `vector_ar` and `hawkes`,
    /// `sqrt(2)` unless set -- the estimation variance of a row the fit has
    /// not seen no larger than the noise -- the only guard of their early
    /// rows beyond a unique fit; on every other model off, infinite, unless
    /// set: those keep their `min_weight` defaults.
    pub fn max_error_inflation_or_default(&self) -> f64 {
        let default = if self.reads_inflation_form() {
            2f64.sqrt()
        } else {
            f64::INFINITY
        };
        self.max_error_inflation.map_or(default, |v| v.0)
    }

    /// The sharpness of `emit_averaged`'s weights as given; `None`, the
    /// default, is half the score's weight counted in rows, read at the row.
    pub fn average_eta_given(&self) -> Option<f64> {
        self.average_eta.map(|n| n.0)
    }

    /// Whether `emit_selected` or `emit_averaged` ranks the slots on a
    /// score at one memory ([`Self::selection_decay`]): not under `"own"`.
    pub fn ranks_on_score(&self) -> bool {
        (self.emit_selected || self.emit_averaged)
            && !self.model.predicts_no_target()
            && !matches!(self.selection_half_life, Some(SelectionMemory::Own))
    }

    /// The memory `emit_selected` and `emit_averaged` rank the slots on:
    /// `None` for each slot's own `sigma` (`"own"`), else one decay. The
    /// default is the geometric mean of the grid's finite half-lives
    /// (infinite where every one is): the grid is where the stream's time
    /// scale is said to lie, and its centre on the log scale is the memory
    /// whose worst mismatch, in ratio, to any member is least.
    pub fn selection_decay(&self) -> Option<Decay> {
        match &self.selection_half_life {
            Some(SelectionMemory::Own) => None,
            Some(SelectionMemory::Span(s)) => Some(Decay::Halflife(s.value())),
            None => {
                let finite: Vec<f64> = self
                    .decays()
                    .unwrap_or_default()
                    .iter()
                    .map(|(_, d)| match *d {
                        Decay::Halflife(h) => h,
                        Decay::Lam(l) if l < 1.0 => -1.0 / l.log2(),
                        Decay::Lam(_) => f64::INFINITY,
                    })
                    .filter(|h| h.is_finite())
                    .collect();
                Some(Decay::Halflife(if finite.is_empty() {
                    f64::INFINITY
                } else {
                    (finite.iter().map(|h| h.ln()).sum::<f64>() / finite.len() as f64).exp()
                }))
            }
        }
    }

    /// `error_inflation_form` and `selection_half_life`, each problem added
    /// to `no`.
    pub(super) fn check_warmup_rules(&self, no: &mut Refusals) {
        let name = &self.name;
        if let Some(form) = self.error_inflation_form.as_deref() {
            if !ERROR_INFLATION_FORMS.contains(&form) {
                no.refuse(format!(
                    "spec {name:?}: error_inflation_form must be \"bound\" or \"in_sample\", but \
                     it is {form:?}. Use one of those words."
                ));
            } else if !self.reads_inflation_form() {
                no.refuse(format!(
                    "spec {name:?}: error_inflation_form chooses the noise gate's statistic of \
                     ewridge, ar, vector_ar and hawkes, but {} reads none. Leave out \
                     error_inflation_form.",
                    self.model.kind_name()
                ));
            }
        }
        if let Some(memory) = &self.selection_half_life {
            if !(self.emit_selected || self.emit_averaged) {
                no.refuse(format!(
                    "spec {name:?}: selection_half_life applies only when emit_selected or \
                     emit_averaged is on, but both are off. Turn one on, or leave out \
                     selection_half_life."
                ));
            }
            // NaN is refused with the rest.
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            let refused = |h: f64| !(h > 0.0);
            if let Some(h) = memory.span().map(Span::value)
                && refused(h)
            {
                no.refuse(format!(
                    "spec {name:?}: selection_half_life must be above 0, but it is {h}. Set \
                     selection_half_life to a positive number of clock units, to inf to rank \
                     the slots on every row so far, or to \"own\" to rank each on its own sigma."
                ));
            }
        }
    }
}
