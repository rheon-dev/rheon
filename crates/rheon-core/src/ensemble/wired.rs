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
        return Err(damaged(kind, format!("its base is one it does not hold: {why}")));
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
        impl $ty<EnsembleBase> {
            /// A wrapper over `base`, refused where a wrapper does not hold
            /// it ([`EnsembleBase::refusal`]).
            ///
            /// # Errors
            ///
            /// The base's refusal, or the configuration's.
            pub fn wired(cfg: $cfg, base: EnsembleBase) -> Result<Self, String> {
                admitted($kind, &base)?;
                Self::new(cfg, base)
            }

            fn restored_at(self, schema: u32) -> Result<Self, StateError> {
                self.try_replace_bases(|template, members| {
                    restore_bases($kind, schema, template, members)
                })?
                .validate_restored()
                .map_err(StateError::Invalid)
            }
        }

        impl OnlineModel for $ty<EnsembleBase> {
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
                let counts = counts_extra(self.cfg().emit_n_replaced, self.n_drifts_detected());
                self.step_into(x, y, d_clock, weight, out);
                out.extra = counts;
            }

            fn predict(&self, x: &[f64], d_clock: f64) -> Step {
                if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
                    return refused;
                }
                let mut out = Step::default();
                self.predict_into(x, d_clock, &mut out);
                out.extra = counts_extra(self.cfg().emit_n_replaced, self.n_drifts_detected());
                out
            }

            fn predict_with_floor(
                &mut self,
                x: &[f64],
                y: &[Option<f64>],
                d_clock: f64,
                floor: f64,
            ) -> Step {
                let saved = self.replace_min_weight(floor);
                let out = OnlineModel::predict_with(self, x, y, d_clock);
                self.replace_min_weight(saved);
                out
            }

            fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
                $ty::target_n_eff_into(self, out)
            }

            /// The run's cap: the members give up what they can to fit
            /// under a smaller one. A cap the structure cannot fit under is
            /// set as it stands, and [`Self::held_state`] then has the load
            /// refused in the cap's words.
            fn set_state_cap(&mut self, cap: Option<u64>) {
                if $ty::set_state_cap(self, cap).is_err() {
                    self.replace_cap(cap);
                }
            }

            fn held_state(&self) -> Option<(u64, u64)> {
                Some((self.reserved_bytes(), self.cfg().cap()))
            }

            fn grown_bytes(&self) -> Option<u64> {
                Some(self.reserved_bytes())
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
                $ty::n_features(self)
            }

            fn n_outputs(&self) -> usize {
                let f: fn(&Self) -> usize = $no;
                f(self)
            }
        }
    };
}

wired_wrapper!(
    OnlineBaggingClassifier, OnlineBaggingClassifierCfg, OnlineBaggingClassifier,
    "online_bagging_classifier",
    n_targets = |_| 1,
    n_outputs = |m| 1 + m.n_classes()
);
wired_wrapper!(
    OnlineBaggingRegressor, OnlineBaggingRegressorCfg, OnlineBaggingRegressor,
    "online_bagging_regressor",
    n_targets = |m| m.cfg().n_targets,
    n_outputs = |m| m.cfg().n_targets
);
wired_wrapper!(
    OnlineBoostingClassifier, OnlineBoostingClassifierCfg, OnlineBoostingClassifier,
    "online_boosting_classifier",
    n_targets = |_| 1,
    n_outputs = |m| 1 + m.n_classes()
);
