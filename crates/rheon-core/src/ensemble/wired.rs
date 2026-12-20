//! The wrappers as wired models: [`OnlineModel`] over an [`EnsembleBase`],
//! their saved forms ([`ModelState::OnlineBaggingClassifier`],
//! [`ModelState::OnlineBaggingRegressor`],
//! [`ModelState::OnlineBoostingClassifier`]), and their load, which runs the
//! template and every member through its own kind's `restore` at the
//! file's schema ([`EnsembleBase::restored_at`]).

use crate::ensemble::{
    EnsembleBase, OnlineBaggingClassifier, OnlineBaggingClassifierCfg, OnlineBaggingRegressor,
    OnlineBaggingRegressorCfg, OnlineBoostingClassifier, OnlineBoostingClassifierCfg,
};
use crate::model::{
    Extra, ModelState, OnlineModel, Reason, State, StateError, Step, check_schema, damaged,
};
use serde::{Deserialize, Serialize};

/// A wrapper over the closed base set as a model a bank runs: the generic
/// wrapper `T` under [`OnlineModel`]. The generic wrappers keep inherent
/// `step`, `step_into`, `predict` and `set_state_cap` of their own, which
/// refuse no unusable value and emit no `n_replaced`; a method call on the
/// wrapper itself would reach those before the trait's, so the trait is
/// implemented on this newtype, which has no method of a trait's name, and
/// every call through it is the trait's. Saved as `T` itself
/// (`serde(transparent)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Wired<T>(T);

impl<T> Wired<T> {
    /// The wrapper it runs.
    #[inline]
    pub fn inner(&self) -> &T {
        &self.0
    }
}

/// Online bagging over a classifier of the closed set, as a bank runs it.
pub type BaggingClassifierModel = Wired<OnlineBaggingClassifier<EnsembleBase>>;
/// Online bagging over a regressor of the closed set, as a bank runs it.
pub type BaggingRegressorModel = Wired<OnlineBaggingRegressor<EnsembleBase>>;
/// Online boosting over a classifier of the closed set, as a bank runs it.
pub type BoostingClassifierModel = Wired<OnlineBoostingClassifier<EnsembleBase>>;

/// The template and the members loaded through their own kind's
/// `restore` at the file's schema (a base's refusal passes through as it
/// stands, naming its kind), each member of the template's kind and
/// settings, and the template a base a wrapper holds
/// ([`EnsembleBase::refusal`]).
fn restore_bases(
    kind: &str,
    schema: u32,
    template: EnsembleBase,
    members: Vec<EnsembleBase>,
) -> Result<(EnsembleBase, Vec<EnsembleBase>), StateError> {
    let template = template.restored_at(schema)?;
    if let Some(why) = template.refusal() {
        return Err(damaged(
            kind,
            format!("its base is one it does not hold: {why}"),
        ));
    }
    let mut out = Vec::with_capacity(members.len());
    for (i, m) in members.into_iter().enumerate() {
        let m = m.restored_at(schema)?;
        if !template.same_settings(&m) {
            return Err(damaged(
                kind,
                format!("its member {i} is not of its base's kind and settings"),
            ));
        }
        out.push(m);
    }
    Ok((template, out))
}

/// The base a new wrapper is built over, refused where a wrapper does not
/// hold it ([`EnsembleBase::refusal`]).
fn admitted(owner: &str, base: &EnsembleBase) -> Result<(), String> {
    match base.refusal() {
        Some(why) => Err(format!("{owner}: {why}")),
        None => Ok(()),
    }
}

/// The drift replacements before the row, where the configuration asks
/// for them (`emit_n_replaced`).
fn counts_extra(on: bool, n: u64) -> Option<Extra> {
    on.then(|| Extra::Counts {
        counts: vec![n as f64],
    })
}

macro_rules! wired_wrapper {
    (
        $ty:ident, $cfg:ident, $variant:ident, $kind:literal,
        n_targets = $nt:expr, n_outputs = $no:expr
    ) => {
        impl Wired<$ty<EnsembleBase>> {
            /// A wrapper over `base`, refused where a wrapper does not hold
            /// it ([`EnsembleBase::refusal`]).
            ///
            /// # Errors
            ///
            /// The base's refusal, or the configuration's.
            pub fn over(cfg: $cfg, base: EnsembleBase) -> Result<Self, String> {
                admitted($kind, &base)?;
                $ty::new(cfg, base).map(Wired)
            }

            /// Its configuration.
            #[inline]
            pub fn cfg(&self) -> &$cfg {
                self.0.cfg()
            }

            /// The accumulated weight before the next row's update and its
            /// decay (the same as its base's).
            #[inline]
            pub fn n_eff(&self) -> f64 {
                self.0.n_eff()
            }

            /// The members replaced on a drift since the model began.
            #[inline]
            pub fn n_drifts_detected(&self) -> u64 {
                self.0.n_drifts_detected()
            }

            /// The saved state, held first to what `new` holds its settings
            /// to, then its bases to the kinds the wrapper holds, then its
            /// structure.
            fn restored_at(self, schema: u32) -> Result<Self, StateError> {
                crate::model::check_cfg($kind, self.0.cfg().validate())?;
                self.0
                    .try_replace_bases(|template, members| {
                        restore_bases($kind, schema, template, members)
                    })?
                    .validate_restored()
                    .map(Wired)
                    .map_err(StateError::Invalid)
            }
        }

        impl OnlineModel for Wired<$ty<EnsembleBase>> {
            /// The nulls the read names: before any row is learned, its
            /// warm-up; after, a pool no labelled row has reached yet.
            #[inline]
            fn name_nulls(&self, out: &mut Step) {
                let reason = if out.n_eff > 0.0 {
                    Reason::NotIdentified
                } else {
                    Reason::WarmRows
                };
                out.withhold_nan(reason);
            }

            fn step_row_into(
                &mut self,
                x: &[f64],
                y: &[Option<f64>],
                d_clock: f64,
                weight: f64,
                out: &mut Step,
            ) {
                if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
                    *out = refused;
                    return;
                }
                let counts = counts_extra(self.0.cfg().emit_n_replaced, self.0.n_drifts_detected());
                self.0.step_into(x, y, d_clock, weight, out);
                out.extra = counts;
            }

            fn predict(&self, x: &[f64], d_clock: f64) -> Step {
                if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
                    return refused;
                }
                let mut out = Step::default();
                self.0.predict_into(x, d_clock, &mut out);
                out.extra = counts_extra(self.0.cfg().emit_n_replaced, self.0.n_drifts_detected());
                out
            }

            fn predict_with_floor(
                &mut self,
                x: &[f64],
                y: &[Option<f64>],
                d_clock: f64,
                floor: f64,
            ) -> Step {
                let saved = self.0.replace_min_weight(floor);
                let out = OnlineModel::predict_with(self, x, y, d_clock);
                self.0.replace_min_weight(saved);
                out
            }

            fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
                self.0.target_n_eff_into(out)
            }

            /// The run's cap: the members give up what they can to fit
            /// under a smaller one. A cap the structure cannot fit under is
            /// set as it stands, and [`Self::held_state`] then has the load
            /// refused in the cap's words.
            fn set_state_cap(&mut self, cap: Option<u64>) {
                if self.0.set_state_cap(cap).is_err() {
                    self.0.replace_cap(cap);
                }
            }

            fn held_state(&self) -> Option<(u64, u64)> {
                Some((self.0.reserved_bytes(), self.0.cfg().cap()))
            }

            fn grown_bytes(&self) -> Option<u64> {
                Some(self.0.reserved_bytes())
            }

            fn state(&self) -> State {
                State::new(ModelState::$variant(Box::new(self.clone())))
            }

            fn restore(s: &State) -> Result<Self, StateError> {
                check_schema(s)?;
                match &s.model {
                    ModelState::$variant(m) => (**m).clone().restored_at(s.schema_version),
                    other => Err(StateError::WrongModel {
                        expected: $kind,
                        found: other.kind(),
                    }),
                }
            }

            fn n_targets(&self) -> usize {
                let f: fn(&Self) -> usize = $nt;
                f(self)
            }

            fn n_features(&self) -> usize {
                self.0.n_features()
            }

            fn n_outputs(&self) -> usize {
                let f: fn(&Self) -> usize = $no;
                f(self)
            }
        }
    };
}

wired_wrapper!(
    OnlineBaggingClassifier,
    OnlineBaggingClassifierCfg,
    OnlineBaggingClassifier,
    "online_bagging_classifier",
    n_targets = |_| 1,
    n_outputs = |m| 1 + m.0.n_classes()
);
wired_wrapper!(
    OnlineBaggingRegressor,
    OnlineBaggingRegressorCfg,
    OnlineBaggingRegressor,
    "online_bagging_regressor",
    n_targets = |m| m.0.cfg().n_targets,
    n_outputs = |m| m.0.cfg().n_targets
);
wired_wrapper!(
    OnlineBoostingClassifier,
    OnlineBoostingClassifierCfg,
    OnlineBoostingClassifier,
    "online_boosting_classifier",
    n_targets = |_| 1,
    n_outputs = |m| 1 + m.0.n_classes()
);
