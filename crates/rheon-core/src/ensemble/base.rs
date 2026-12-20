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
//! would let a file's bytes set the depth of its load. And no base that
//! draws random numbers of its own: a member is a clone of the template,
//! so members that drew would share the template's stream and draw alike
//! at the same counter, and a replacement would replay the stream of the
//! member it replaced. Admitting them waits on a stream a member, kept in
//! the saved form. Opening the set later changes no file; closing it would
//! strand the states of a kind withdrawn.

use serde::{Deserialize, Serialize};

use crate::ensemble::EnsembleMember;
use crate::model::{ModelState, OnlineModel, State, StateError, Step};
use crate::{
    EwClass, EwRidge, Ftrl, HatClassifier, HatRegressor, HoeffdingTreeClassifier,
    HoeffdingTreeRegressor, Krls, Pa, Rls, Sgd,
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
        }
    }

    /// The kind's name, as [`ModelState::kind`] gives it.
    pub fn kind(&self) -> &'static str {
        self.clone().into_model_state().kind()
    }

    /// Why a wrapper does not hold this base, `None` where it does: a
    /// Hoeffding adaptive tree that draws its leaves' bootstrap weights
    /// (`bootstrap_sampling`) would draw alike in every member.
    pub fn refusal(&self) -> Option<String> {
        let draws = match self {
            Self::HatClassifier(m) => m.cfg().bootstrap_sampling,
            Self::HatRegressor(m) => m.cfg().bootstrap_sampling,
            _ => false,
        };
        draws.then(|| {
            format!(
                "a {} base that draws its own bootstrap weights would draw the same numbers in \
                 every member, since each member is a copy of one base. Set its \
                 bootstrap_sampling to false.",
                self.kind()
            )
        })
    }

    /// Whether `other` is of this base's kind and holds its settings, as
    /// every member of a wrapper must.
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
            (Self::HatClassifier(a), Self::HatClassifier(b)) => a.cfg() == b.cfg(),
            (Self::HatRegressor(a), Self::HatRegressor(b)) => a.cfg() == b.cfg(),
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
}
