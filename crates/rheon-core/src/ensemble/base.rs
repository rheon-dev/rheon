//! The base learners a wrapper may hold, as a closed set ([`EnsembleBase`]).
//!
//! **The saved form is the kind's own.** A member, and the template, is
//! written as its kind's own [`ModelState`] form: `{"HoeffdingTreeClassifier":
//! {...}}`, the same tag and the same payload. serde writes an enum's
//! variant as a one-entry map from its name to its payload, so an enum
//! whose variants carry `ModelState`'s names and payload types writes
//! `ModelState`'s bytes; a test holds the two byte for byte for every kind
//! here. One registry of tags stays one, and a member's bytes are covered
//! by its kind's own frozen fixtures.
//!
//! **Each member loads through its kind's own `restore`**, at the file's
//! schema ([`EnsembleBase::restored_at`]): a kind's loaders live in its
//! `restore`, keyed on the schema the file was written at, so a member
//! decoded straight into its struct would skip them the first time its
//! kind's layout changes, and be read under another meaning.
//!
//! **The set is closed, and starts small.** No wrapper or forest is a base:
//! a bag of bags is a bag of `M x M'` members under product-Poisson weights
//! that splits one byte cap `M x M'` ways, and an enum that held itself
//! would let a file's bytes set the depth of its load. Opening the set
//! later changes no file; closing it would strand the states of a kind
//! withdrawn.
//!
//! **A base that draws random numbers draws apart in each member** (a
//! Hoeffding adaptive tree's `bootstrap_sampling`). A member is a clone of
//! the template, so on the template's stream every member would draw the
//! same numbers at the same counter, and a replacement would replay the
//! member it replaced. The wrapper gives each member a child stream of its
//! own ([`DrawStream::child`](crate::philox::DrawStream::child)), kept in
//! the member's settings: ids 1 to `M` at the start, and the next one up for
//! each replacement, so none is used twice. A base that draws nothing keeps
//! stream 0, which its saved form leaves out.

use serde::{Deserialize, Serialize};

use crate::ensemble::EnsembleMember;
use crate::model::{ModelState, OnlineModel, State, StateError, Step};
use crate::{
    AmRules, Decay, EwClass, EwRidge, Expectile, Ftrl, Glm, HatClassifier, HatRegressor,
    HoeffdingTreeClassifier, HoeffdingTreeRegressor, Isotonic, Krls, Lasso, Pa, Rls, Robust, Sgd,
    SgtClassifier, SgtRegressor,
};

/// A base learner an online bagging or boosting wrapper holds: one of a
/// closed set of kinds, each written as its kind's own [`ModelState`] form
/// ([module docs](self)).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EnsembleBase {
    EwRidge(Box<EwRidge>),
    Rls(Box<Rls>),
    Ftrl(Box<Ftrl>),
    Sgd(Box<Sgd>),
    Pa(Box<Pa>),
    EwClass(Box<EwClass>),
    Krls(Box<Krls>),
    HoeffdingTreeClassifier(Box<HoeffdingTreeClassifier>),
    HoeffdingTreeRegressor(Box<HoeffdingTreeRegressor>),
    HatClassifier(Box<HatClassifier>),
    HatRegressor(Box<HatRegressor>),
    Lasso(Box<Lasso>),
    Glm(Box<Glm>),
    Robust(Box<Robust>),
    Expectile(Box<Expectile>),
    Isotonic(Box<Isotonic>),
    SgtClassifier(Box<SgtClassifier>),
    SgtRegressor(Box<SgtRegressor>),
    AmRules(Box<AmRules>),
}

/// Every variant, a body over the boxed model `$m`.
macro_rules! each_base {
    ($self:expr, $m:ident => $body:expr) => {
        match $self {
            EnsembleBase::EwRidge($m) => $body,
            EnsembleBase::Rls($m) => $body,
            EnsembleBase::Ftrl($m) => $body,
            EnsembleBase::Sgd($m) => $body,
            EnsembleBase::Pa($m) => $body,
            EnsembleBase::EwClass($m) => $body,
            EnsembleBase::Krls($m) => $body,
            EnsembleBase::HoeffdingTreeClassifier($m) => $body,
            EnsembleBase::HoeffdingTreeRegressor($m) => $body,
            EnsembleBase::HatClassifier($m) => $body,
            EnsembleBase::HatRegressor($m) => $body,
            EnsembleBase::Lasso($m) => $body,
            EnsembleBase::Glm($m) => $body,
            EnsembleBase::Robust($m) => $body,
            EnsembleBase::Expectile($m) => $body,
            EnsembleBase::Isotonic($m) => $body,
            EnsembleBase::SgtClassifier($m) => $body,
            EnsembleBase::SgtRegressor($m) => $body,
            EnsembleBase::AmRules($m) => $body,
        }
    };
}

impl EnsembleBase {
    /// The kinds a wrapper holds, by their spec names.
    pub const KINDS: &'static [&'static str] = &[
        "ewridge",
        "rls",
        "ftrl",
        "sgd",
        "pa",
        "ew_class",
        "krls",
        "hoeffding_tree_classifier",
        "hoeffding_tree_regressor",
        "hat_classifier",
        "hat_regressor",
        "lasso",
        "glm",
        "huber",
        "quantile",
        "expectile",
        "isotonic",
        "sgt_classifier",
        "sgt_regressor",
        "amrules",
    ];

    /// A wrapper's base from a model's state, or the state back where its
    /// kind is not one a wrapper holds.
    pub fn from_model_state(m: ModelState) -> Result<Self, ModelState> {
        Ok(match m {
            ModelState::EwRidge(b) => Self::EwRidge(b),
            ModelState::Rls(b) => Self::Rls(b),
            ModelState::Ftrl(b) => Self::Ftrl(b),
            ModelState::Sgd(b) => Self::Sgd(b),
            ModelState::Pa(b) => Self::Pa(b),
            ModelState::EwClass(b) => Self::EwClass(b),
            ModelState::Krls(b) => Self::Krls(b),
            ModelState::HoeffdingTreeClassifier(b) => Self::HoeffdingTreeClassifier(b),
            ModelState::HoeffdingTreeRegressor(b) => Self::HoeffdingTreeRegressor(b),
            ModelState::HatClassifier(b) => Self::HatClassifier(b),
            ModelState::HatRegressor(b) => Self::HatRegressor(b),
            ModelState::Lasso(b) => Self::Lasso(b),
            ModelState::Glm(b) => Self::Glm(b),
            ModelState::Robust(b) => Self::Robust(b),
            ModelState::Expectile(b) => Self::Expectile(b),
            ModelState::Isotonic(b) => Self::Isotonic(b),
            ModelState::SgtClassifier(b) => Self::SgtClassifier(b),
            ModelState::SgtRegressor(b) => Self::SgtRegressor(b),
            ModelState::AmRules(b) => Self::AmRules(b),
            other => return Err(other),
        })
    }

    /// The model's state as its own kind writes it.
    pub fn into_model_state(self) -> ModelState {
        match self {
            Self::EwRidge(b) => ModelState::EwRidge(b),
            Self::Rls(b) => ModelState::Rls(b),
            Self::Ftrl(b) => ModelState::Ftrl(b),
            Self::Sgd(b) => ModelState::Sgd(b),
            Self::Pa(b) => ModelState::Pa(b),
            Self::EwClass(b) => ModelState::EwClass(b),
            Self::Krls(b) => ModelState::Krls(b),
            Self::HoeffdingTreeClassifier(b) => ModelState::HoeffdingTreeClassifier(b),
            Self::HoeffdingTreeRegressor(b) => ModelState::HoeffdingTreeRegressor(b),
            Self::HatClassifier(b) => ModelState::HatClassifier(b),
            Self::HatRegressor(b) => ModelState::HatRegressor(b),
            Self::Lasso(b) => ModelState::Lasso(b),
            Self::Glm(b) => ModelState::Glm(b),
            Self::Robust(b) => ModelState::Robust(b),
            Self::Expectile(b) => ModelState::Expectile(b),
            Self::Isotonic(b) => ModelState::Isotonic(b),
            Self::SgtClassifier(b) => ModelState::SgtClassifier(b),
            Self::SgtRegressor(b) => ModelState::SgtRegressor(b),
            Self::AmRules(b) => ModelState::AmRules(b),
        }
    }

    /// The kind's spec name: [`ModelState::kind`]'s, and `huber` or
    /// `quantile` for the state the two share.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Robust(m) => m.cfg().kind(),
            _ => self.clone().into_model_state().kind(),
        }
    }

    /// The room, in bytes, this fresh base may give the buffers its refit
    /// of the first rows holds, as a member with `share` bytes of the
    /// wrapper's cap (`ensemble::refit_member`); `None` for a base that has
    /// no such refit.
    pub fn refit_room(&self, share: u64) -> Option<u64> {
        match self {
            Self::Glm(m) => Some(crate::ensemble::refit_room(&**m, share)),
            Self::Robust(m) => Some(crate::ensemble::refit_room(&**m, share)),
            Self::Sgd(m) if m.refit_reservation() > 0 => {
                Some(crate::ensemble::refit_room(&**m, share))
            }
            Self::Expectile(m) => Some(crate::ensemble::refit_room(&**m, share)),
            _ => None,
        }
    }

    /// The dictionary a `krls` base with no `max_atoms` of its own keeps as
    /// a member with `share` bytes of the wrapper's cap
    /// (`ensemble::krls_member`): the most atoms the share holds full, up to
    /// the model's default. One where not even one fits, for the wrapper to
    /// refuse by its bytes; `None` for a window and for any other base.
    pub fn default_atoms(&self, share: u64) -> Option<usize> {
        match self {
            Self::Krls(m) => crate::ensemble::atoms_in(m, share),
            _ => None,
        }
    }

    /// Whether `other` is of this base's kind and holds its settings, as
    /// every member of a wrapper must: all but the stream a base that draws
    /// draws from, each member's own.
    pub fn same_settings(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::EwRidge(a), Self::EwRidge(b)) => a.cfg() == b.cfg(),
            (Self::Rls(a), Self::Rls(b)) => a.cfg() == b.cfg(),
            (Self::Ftrl(a), Self::Ftrl(b)) => a.cfg() == b.cfg(),
            (Self::Sgd(a), Self::Sgd(b)) => a.cfg() == b.cfg(),
            (Self::Pa(a), Self::Pa(b)) => a.cfg() == b.cfg(),
            (Self::EwClass(a), Self::EwClass(b)) => a.cfg() == b.cfg(),
            (Self::Krls(a), Self::Krls(b)) => a.cfg() == b.cfg(),
            (Self::HoeffdingTreeClassifier(a), Self::HoeffdingTreeClassifier(b)) => {
                a.cfg() == b.cfg()
            }
            (Self::HoeffdingTreeRegressor(a), Self::HoeffdingTreeRegressor(b)) => {
                a.cfg() == b.cfg()
            }
            (Self::HatClassifier(a), Self::HatClassifier(b)) => a.same_settings_but_stream(b),
            (Self::HatRegressor(a), Self::HatRegressor(b)) => a.same_settings_but_stream(b),
            (Self::Lasso(a), Self::Lasso(b)) => a.cfg() == b.cfg(),
            (Self::Glm(a), Self::Glm(b)) => a.cfg() == b.cfg(),
            (Self::Robust(a), Self::Robust(b)) => a.cfg() == b.cfg(),
            (Self::Expectile(a), Self::Expectile(b)) => a.cfg() == b.cfg(),
            (Self::Isotonic(a), Self::Isotonic(b)) => a.cfg() == b.cfg(),
            (Self::SgtClassifier(a), Self::SgtClassifier(b)) => a.cfg() == b.cfg(),
            (Self::SgtRegressor(a), Self::SgtRegressor(b)) => a.cfg() == b.cfg(),
            (Self::AmRules(a), Self::AmRules(b)) => a.cfg() == b.cfg(),
            _ => false,
        }
    }

    /// This base loaded through its own kind's `restore` at `schema`, the
    /// schema of the file it was read from: its loaders, its settings'
    /// checks and its own validation, which a member decoded in place would
    /// skip.
    ///
    /// # Errors
    ///
    /// The kind's own refusal of the state.
    pub fn restored_at(self, schema: u32) -> Result<Self, StateError> {
        let s = State {
            schema_version: schema,
            model: self.into_model_state(),
        };
        Ok(match &s.model {
            ModelState::EwRidge(_) => Self::EwRidge(Box::new(EwRidge::restore(&s)?)),
            ModelState::Rls(_) => Self::Rls(Box::new(Rls::restore(&s)?)),
            ModelState::Ftrl(_) => Self::Ftrl(Box::new(Ftrl::restore(&s)?)),
            ModelState::Sgd(_) => Self::Sgd(Box::new(Sgd::restore(&s)?)),
            ModelState::Pa(_) => Self::Pa(Box::new(Pa::restore(&s)?)),
            ModelState::EwClass(_) => Self::EwClass(Box::new(EwClass::restore(&s)?)),
            ModelState::Krls(_) => Self::Krls(Box::new(Krls::restore(&s)?)),
            ModelState::HoeffdingTreeClassifier(_) => {
                Self::HoeffdingTreeClassifier(Box::new(HoeffdingTreeClassifier::restore(&s)?))
            }
            ModelState::HoeffdingTreeRegressor(_) => {
                Self::HoeffdingTreeRegressor(Box::new(HoeffdingTreeRegressor::restore(&s)?))
            }
            ModelState::HatClassifier(_) => {
                Self::HatClassifier(Box::new(HatClassifier::restore(&s)?))
            }
            ModelState::HatRegressor(_) => Self::HatRegressor(Box::new(HatRegressor::restore(&s)?)),
            ModelState::Lasso(_) => Self::Lasso(Box::new(Lasso::restore(&s)?)),
            ModelState::Glm(_) => Self::Glm(Box::new(Glm::restore(&s)?)),
            ModelState::Robust(_) => Self::Robust(Box::new(Robust::restore(&s)?)),
            ModelState::Expectile(_) => Self::Expectile(Box::new(Expectile::restore(&s)?)),
            ModelState::Isotonic(_) => Self::Isotonic(Box::new(Isotonic::restore(&s)?)),
            ModelState::SgtClassifier(_) => {
                Self::SgtClassifier(Box::new(SgtClassifier::restore(&s)?))
            }
            ModelState::SgtRegressor(_) => Self::SgtRegressor(Box::new(SgtRegressor::restore(&s)?)),
            ModelState::AmRules(_) => Self::AmRules(Box::new(AmRules::restore(&s)?)),
            other => {
                return Err(StateError::WrongModel {
                    expected: "a wrapper's base",
                    found: other.kind(),
                });
            }
        })
    }
}

impl EnsembleMember for EnsembleBase {
    #[inline]
    fn member_decay_factor(&self, decay: Decay, d_clock: f64) -> f64 {
        each_base!(self, m => EnsembleMember::member_decay_factor(&**m, decay, d_clock))
    }

    #[inline]
    fn member_n_features(&self) -> usize {
        each_base!(self, m => EnsembleMember::member_n_features(&**m))
    }

    #[inline]
    fn member_n_targets(&self) -> usize {
        each_base!(self, m => EnsembleMember::member_n_targets(&**m))
    }

    #[inline]
    fn member_n_outputs(&self) -> usize {
        each_base!(self, m => EnsembleMember::member_n_outputs(&**m))
    }

    #[inline]
    fn member_predict_into(&self, x: &[f64], d_clock: f64, out: &mut Step) {
        each_base!(self, m => EnsembleMember::member_predict_into(&**m, x, d_clock, out));
    }

    #[inline]
    fn member_predict_pair_into(
        &self,
        x: &[f64],
        d_clock: f64,
        out: &mut Step,
        pair: &mut [f64],
    ) -> bool {
        each_base!(self, m => EnsembleMember::member_predict_pair_into(&**m, x, d_clock, out, pair))
    }

    #[inline]
    fn member_step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        each_base!(self, m => EnsembleMember::member_step_into(&mut **m, x, y, d_clock, weight, out));
    }

    #[inline]
    fn member_step_repeated_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        k: u64,
        out: &mut Step,
    ) {
        each_base!(self, m => EnsembleMember::member_step_repeated_into(
            &mut **m, x, y, d_clock, weight, k, out
        ));
    }

    #[inline]
    fn member_hold_row_age(&mut self, age: f64, clock: f64) {
        each_base!(self, m => EnsembleMember::member_hold_row_age(&mut **m, age, clock));
    }

    #[inline]
    fn member_hold_places(&mut self, at: crate::Stamp, learned: crate::Stamp) {
        each_base!(self, m => EnsembleMember::member_hold_places(&mut **m, at, learned));
    }

    #[inline]
    fn member_set_state_cap(&mut self, cap: Option<u64>) -> Result<(), String> {
        each_base!(self, m => EnsembleMember::member_set_state_cap(&mut **m, cap))
    }

    #[inline]
    fn member_state_bytes(&self) -> u64 {
        each_base!(self, m => EnsembleMember::member_state_bytes(&**m))
    }

    #[inline]
    fn member_reserved_bytes(&self) -> u64 {
        each_base!(self, m => EnsembleMember::member_reserved_bytes(&**m))
    }

    #[inline]
    fn member_sound(&self) -> bool {
        each_base!(self, m => EnsembleMember::member_sound(&**m))
    }

    #[inline]
    fn member_refit_bytes(&self) -> u64 {
        each_base!(self, m => EnsembleMember::member_refit_bytes(&**m))
    }

    #[inline]
    fn member_refit_waits(&self) -> bool {
        each_base!(self, m => EnsembleMember::member_refit_waits(&**m))
    }

    fn member_lower(&self, share: u64) -> Option<String> {
        each_base!(self, m => EnsembleMember::member_lower(&**m, share))
    }

    #[inline]
    fn member_row_bytes(&self) -> Option<u64> {
        each_base!(self, m => EnsembleMember::member_row_bytes(&**m))
    }

    #[inline]
    fn member_over_cap(&self) -> Option<u64> {
        each_base!(self, m => EnsembleMember::member_over_cap(&**m))
    }

    #[inline]
    fn member_take_warning(&mut self) -> bool {
        each_base!(self, m => EnsembleMember::member_take_warning(&mut **m))
    }

    #[inline]
    fn member_mark_warned(&mut self) {
        each_base!(self, m => EnsembleMember::member_mark_warned(&mut **m));
    }

    #[inline]
    fn member_warned(&self) -> bool {
        each_base!(self, m => EnsembleMember::member_warned(&**m))
    }

    #[inline]
    fn member_stream(&self) -> Option<u64> {
        each_base!(self, m => EnsembleMember::member_stream(&**m))
    }

    #[inline]
    fn member_set_stream(&mut self, stream: u64) {
        each_base!(self, m => EnsembleMember::member_set_stream(&mut **m, stream));
    }
}

#[cfg(test)]
mod base_q_tests;
#[cfg(test)]
mod survivor_tests;
