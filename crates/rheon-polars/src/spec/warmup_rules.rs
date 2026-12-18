//! Two keywords and the defaults they head: `error_inflation_form`, the
//! noise gate's statistic and the warm-up rule that goes with it, and
//! `selection_half_life`, the memory `emit_selected` and `emit_averaged`
//! rank a grid's slots on; with `max_error_inflation`'s and `average_eta`'s
//! defaults, which read them. Split from `spec.rs` to keep it under the
//! repository's file-size cap.

use rheon_core::{Decay, InflationForm, Refusals};
use serde::{Deserialize, Serialize};

use super::pinned::Era;
use super::{ArLags, ModelKind, Num, Spec};
use crate::span::Span;

/// The words `error_inflation_form` takes, the default first; `kalman`
/// takes `"per_row"` in place of `"in_sample"` ([`KALMAN_INFLATION_FORMS`]).
pub const ERROR_INFLATION_FORMS: [&str; 2] = ["bound", "in_sample"];

/// The words `error_inflation_form` takes on a linear-Gaussian `kalman`, the
/// default first: the bound on the filter's own Kish size, or each row's own
/// `sqrt(1 + z' P⁻ z / R)`, the form a state saved before the bound reads.
pub const KALMAN_INFLATION_FORMS: [&str; 2] = ["bound", "per_row"];

/// A pinned `average_eta` default: a fixed sharpness (`1.0` in 2.1.0 and
/// under `selection_half_life = "own"`), or `"auto"` (`R / 2`, half the
/// least counted slot's scored rows, under score-ranked grids).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AverageEtaPin {
    Fixed(Num),
    Auto,
}

impl Serialize for AverageEtaPin {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Fixed(n) => n.serialize(s),
            Self::Auto => s.serialize_str("auto"),
        }
    }
}

impl<'de> Deserialize<'de> for AverageEtaPin {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = AverageEtaPin;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("average_eta as a number, or \"auto\"")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<AverageEtaPin, E> {
                Ok(AverageEtaPin::Fixed(Num(v)))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<AverageEtaPin, E> {
                Ok(AverageEtaPin::Fixed(Num(v as f64)))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<AverageEtaPin, E> {
                Ok(AverageEtaPin::Fixed(Num(v as f64)))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<AverageEtaPin, E> {
                if v == "auto" {
                    return Ok(AverageEtaPin::Auto);
                }
                Num::from_word(v)
                    .map(AverageEtaPin::Fixed)
                    .ok_or_else(|| E::custom(format!("expected a number or \"auto\", got {v:?}")))
            }
        }
        d.deserialize_any(V)
    }
}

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

    /// Whether the spec takes `error_inflation_form`: the four whose
    /// warm-up reads it ([`Self::reads_inflation_form`]), and `rls` and a
    /// linear-Gaussian `kalman`, whose noise gate alone reads it.
    pub fn takes_inflation_form(&self) -> bool {
        self.reads_inflation_form()
            || matches!(self.model, ModelKind::Rls { .. })
            || self.kalman_is_gaussian_identity()
    }

    /// The words `error_inflation_form` takes on this spec's model.
    pub fn inflation_form_words(&self) -> [&'static str; 2] {
        if matches!(self.model, ModelKind::Kalman { .. }) {
            KALMAN_INFLATION_FORMS
        } else {
            ERROR_INFLATION_FORMS
        }
    }

    /// The form the spec's gate reads, as the spec writes it: `None` on a
    /// model that takes none.
    pub fn inflation_form_word(&self) -> Option<&'static str> {
        let [bound, other] = self.inflation_form_words();
        self.takes_inflation_form().then(|| {
            if self.inflation_form().is_bound() {
                bound
            } else {
                other
            }
        })
    }

    /// Whether the noise gate stands in for the default `min_weight` floor
    /// of `rls` and `kalman`: it reads the bound and is on, so it withholds
    /// while Kish's size is at most `2 k + 1` at `√2` (`k + 1` at any limit),
    /// which the floor of `k` rows never adds to. Under the forms a state
    /// saved before the bound reads, or with the gate off, the floor stays.
    pub(crate) fn gate_replaces_floor(&self) -> bool {
        matches!(self.model, ModelKind::Rls { .. } | ModelKind::Kalman { .. })
            && self.takes_inflation_form()
            && self.inflation_form().is_bound()
            && self.max_error_inflation_or_default().is_finite()
    }

    /// Whether the noise gate reads a statistic of the fit alone, the same
    /// for every row, rather than the row's own: `bound_warmup`, the
    /// stream's, for the four that read it at warm-up; always for `rls`;
    /// under the bound for `kalman`, whose per-row form reads the row.
    pub(crate) fn gate_reads_fit(&self, bound_warmup: bool) -> bool {
        match self.model {
            ModelKind::Rls { .. } => true,
            ModelKind::Kalman { .. } => self.inflation_form().is_bound(),
            _ => bound_warmup,
        }
    }

    /// Whether the noise gate reads the bound statistic, for the notice
    /// that projects it: [`Self::gate_reads_fit`]'s `bound_warmup` for the
    /// four, the spec's form for `rls` and `kalman`; under a dynamic prior
    /// the in-sample form, which the fit given the prior reads.
    pub(crate) fn gate_reads_bound(&self, bound_warmup: bool) -> bool {
        let bound = if self.reads_inflation_form() {
            bound_warmup
        } else {
            self.takes_inflation_form() && self.inflation_form().is_bound()
        };
        bound && !self.model.has_dynamic_prior()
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

    /// The form a new stream's models read: the spec's, else its pin, else
    /// the code's (`bound`).
    pub fn inflation_form(&self) -> InflationForm {
        let form = self
            .error_inflation_form
            .as_deref()
            .or_else(|| self.pins().and_then(|p| p.error_inflation_form.as_deref()));
        match form {
            Some("in_sample" | "per_row") => InflationForm::InSample,
            _ => InflationForm::Bound,
        }
    }

    /// The sharpness of `emit_averaged`'s weights as given or pinned to a
    /// fixed number; `None` means `"auto"` (half the score's weight counted
    /// in rows, read at the row) when ranked on score, or `1.0` when ranked
    /// on `sigma`.
    pub fn average_eta_given(&self) -> Option<f64> {
        if let Some(n) = self.average_eta {
            return Some(n.0);
        }
        match self.pins().and_then(|p| p.average_eta) {
            Some(AverageEtaPin::Fixed(n)) => Some(n.0),
            Some(AverageEtaPin::Auto) | None => None,
        }
    }

    fn selection_memory(&self) -> Option<&SelectionMemory> {
        self.selection_half_life
            .as_ref()
            .or_else(|| self.pins().and_then(|p| p.selection_half_life.as_ref()))
    }

    /// Whether `emit_selected` or `emit_averaged` ranks the slots on a
    /// score at one memory ([`Self::selection_decay`]): not under `"own"`.
    pub fn ranks_on_score(&self) -> bool {
        (self.emit_selected || self.emit_averaged)
            && !self.model.predicts_no_target()
            && !matches!(self.selection_memory(), Some(SelectionMemory::Own))
    }

    fn default_selection_half_life(&self) -> f64 {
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
        if finite.is_empty() {
            f64::INFINITY
        } else if finite.iter().all(|&h| h == finite[0]) {
            finite[0]
        } else {
            (finite.iter().map(|h| h.ln()).sum::<f64>() / finite.len() as f64).exp()
        }
    }

    /// The memory `emit_selected` and `emit_averaged` rank the slots on:
    /// `None` for each slot's own `sigma` (`"own"`), else one decay. The
    /// default is the geometric mean of the grid's finite half-lives
    /// (infinite where every one is): the grid is where the stream's time
    /// scale is said to lie, and its centre on the log scale is the memory
    /// whose worst mismatch, in ratio, to any member is least.
    pub fn selection_decay(&self) -> Option<Decay> {
        match self.selection_memory() {
            Some(SelectionMemory::Own) => None,
            Some(SelectionMemory::Span(s)) => Some(Decay::Halflife(s.value())),
            None => Some(Decay::Halflife(self.default_selection_half_life())),
        }
    }

    pub(super) fn ex_error_inflation_form(&self) -> Option<String> {
        self.error_inflation_form.clone()
    }

    pub(super) fn put_error_inflation_form(&mut self, v: String) {
        self.error_inflation_form = Some(v);
    }

    /// `"bound"` now; 2.1.0 read `"in_sample"`, and on `rls` and `kalman`
    /// 2.2.0 too (`"per_row"` on `kalman`).
    pub(super) fn d_error_inflation_form(&self, era: Era) -> Option<String> {
        self.takes_inflation_form().then(|| {
            match era {
                Era::Current => "bound",
                Era::Released => self.inflation_form_words()[1],
            }
            .into()
        })
    }

    pub(super) fn ex_selection_half_life(&self) -> Option<SelectionMemory> {
        self.selection_half_life.clone()
    }

    pub(super) fn put_selection_half_life(&mut self, v: SelectionMemory) {
        self.selection_half_life = Some(v);
    }

    /// Geometric-mean half-life now; 2.1.0 read `"own"`.
    pub(super) fn d_selection_half_life(&self, era: Era) -> Option<SelectionMemory> {
        if !(self.emit_selected || self.emit_averaged) || self.model.predicts_no_target() {
            return None;
        }
        Some(match era {
            Era::Released => SelectionMemory::Own,
            Era::Current => SelectionMemory::Span(Span::Units(self.default_selection_half_life())),
        })
    }

    /// `error_inflation_form` and `selection_half_life`, each problem added
    /// to `no`.
    pub(super) fn check_warmup_rules(&self, no: &mut Refusals) {
        let name = &self.name;
        if let Some(form) = self.error_inflation_form.as_deref() {
            let [bound, other] = self.inflation_form_words();
            if !self.takes_inflation_form() {
                no.refuse(format!(
                    "spec {name:?}: error_inflation_form chooses the noise gate's statistic of \
                     ewridge, ar, vector_ar, hawkes, rls and a linear-Gaussian kalman, but {} \
                     reads none. Leave out error_inflation_form.",
                    self.model.kind_name()
                ));
            } else if !["bound", "in_sample", "per_row"].contains(&form) {
                no.refuse(format!(
                    "spec {name:?}: error_inflation_form must be \"bound\", \"in_sample\" or \
                     \"per_row\", but it is {form:?}. Use one of those words."
                ));
            } else if form != bound && form != other {
                no.refuse(format!(
                    "spec {name:?}: error_inflation_form {form:?} is not a form {} reads: its \
                     forms are {bound:?} and {other:?}. Use one of those.",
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
