//! The defaults a spec resolved to when its bank was built, kept in the
//! saved spec (review 2026-12-11, BANK-04; the user, 2026-12-12).
//!
//! A setting a spec leaves out takes a default chosen on this side. Before
//! schema 74 a saved spec held only what its writer gave, so the load
//! resolved every default left out again from the code: a default a later
//! release moved moved a saved bank with it, in some settings and not in
//! others (a model's own configuration is in its saved state; a gate, a
//! diagnostic's setting and every group met after the load were read from
//! the code). Now the bank writes each default it resolves into the spec it
//! saves, as [`Pinned`], and reads it back from there: a default the code
//! later moves moves new banks only.
//!
//! **What is pinned, and what is not.** Every default of the stream around
//! the model -- the gates, the drift detector's settings, the conformal
//! step and window, the residual diagnostics' lags and memories -- and the
//! models' own defaults that this release changes (`ridge`, `ftrl`'s `l2`
//! and `standardize`, `sgd`'s `schedule`, `learning_rate` and `power`,
//! `krls`'s `gamma`, `gmm`'s `reg_covar`, the bandit's `alpha`,
//! `half_space_trees`' `limits`, `bocpd`'s `mean_precision_prior`,
//! `prior_level`, `max_break_date_error` and `warm_outlier_threshold`, `ew_cov`'s and `ew_class`'s `shrinkage_target`,
//! `hoeffding_tree_regressor`'s `radius` and `leaf_prediction`, `rls`'s
//! `delta` (`rls_delta`), `pa`'s and `sgd`'s `eps_outlier_threshold`,
//! `sgd`'s `start_outlier_threshold`, and `hoeffding_tree_classifier`'s
//! `split_test`),
//! and internal defaults that have no spec keyword (`bandit_scale`, `bocpd_start`,
//! `refit_rule`, `conformal_p_window_span`, `memory_multiples`,
//! `window_lags_origin`, `outlier_parts`). Left to the code, each for its reason: a setting of the run, not
//! of the fit (`max_state_bytes`, the window and refit budgets, `shards`,
//! `gram_threads`, `max_held_rows`), which the load already takes from the
//! caller; a setting whose absence is a form of its own, not a value
//! (`min_weight`, whose value given withholds the output alone where its
//! default leaves the model its own floor; `robust_se_types`,
//! `on_step_back`, `session_gap`, `coef_every`, the feature KS windows,
//! `conformal_symmetric`); the target's horizon and the
//! lags read from it (`horizon_rows`, `horizon_span`, `robust_se_lags`),
//! which define the target rather than tune a reader; and the model
//! defaults no change of this release touches, which each group's saved
//! model holds already.
//!
//! **A default that moves.** A change to a default that is not pinned yet
//! adds its key here in the same change, with 2.1.0's value as its
//! [`Era::Released`] value, so the states saved before it go on as they
//! were; the review batches that move defaults do so.
//!
//! **A new default.** A key here has four parts: its field of [`Pinned`]
//! and [`PINNED_KEYS`], the spec's own value (`ex_*`, `None` where it
//! leaves it out), where it goes when a comparison spells it out (`put_*`),
//! and its value in each [`Era`] (`d_*`): the code's now, and 2.1.0's,
//! which a state saved before schema 74 is given at its load
//! ([`pin_released`]). A default that moves changes its [`Era::Current`]
//! value alone; `released_defaults_are_frozen` holds the other. Its reader
//! takes the spec's value, else the pin, else the code's. A pin the model
//! hands its own configuration is handed only where the model's own rule
//! now says otherwise (`krls`'s `gamma`), so a configuration saved before
//! keeps its bytes. The fixture `bank_pinned` and
//! `every_pinned_default_is_frozen_by_a_fixture` hold each key frozen.
//!
//! **At a load** the file's spec carries its pins, and the caller's spec is
//! given them ([`Spec::aligned`]) wherever it leaves the setting out: a
//! spec that leaves out what the file gave, outright or as a pin, goes on
//! with the file's value, and says so where the code's is now another.
//! Specs are compared with every pin spelled out on both sides
//! ([`canonical`]): a default written out is the default, and another value
//! is refused as before.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::bandit::AlphaPin;
use super::warmup_rules::{AverageEtaPin, SelectionMemory};
use super::{
    ConformalRate, DriftKind, DriftOptions, FloatOrList, ModelKind, Num, RangeOption, RegCovar,
    Spec,
};
use crate::span::Span;

/// Which defaults a spec is given: the code's, or those of the last
/// release whose saved specs held none (2.1.0, schema 72; 73 was never
/// released and resolved the same).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Era {
    Current,
    Released,
}

impl Era {
    fn num(self, key: &str, v: f64) -> f64 {
        match self {
            Era::Current => code(key, v),
            Era::Released => v,
        }
    }
}

/// A pinned `ridge` default: an absolute penalty (a number or list, as
/// 2.1.0 wrote it) or a variance-relative factor `{"relative": f}` (the
/// default on unstandardized mean-scale `ewridge`, `huber`, and `quantile`).
#[derive(Debug, Clone, PartialEq)]
pub enum RidgePin {
    Absolute(FloatOrList),
    Relative(Num),
}

impl Serialize for RidgePin {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self {
            Self::Absolute(v) => v.serialize(s),
            Self::Relative(n) => {
                let mut m = s.serialize_map(Some(1))?;
                m.serialize_entry("relative", n)?;
                m.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for RidgePin {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = RidgePin;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a ridge number, list of numbers, or {\"relative\": number}")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<RidgePin, E> {
                Ok(RidgePin::Absolute(FloatOrList::Float(Num(v))))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<RidgePin, E> {
                Ok(RidgePin::Absolute(FloatOrList::Float(Num(v as f64))))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<RidgePin, E> {
                Ok(RidgePin::Absolute(FloatOrList::Float(Num(v as f64))))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<RidgePin, E> {
                Num::from_word(v)
                    .map(|n| RidgePin::Absolute(FloatOrList::Float(n)))
                    .ok_or_else(|| E::custom(format!("expected a ridge number, got {v:?}")))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<RidgePin, A::Error> {
                let mut out = Vec::new();
                while let Some(n) = seq.next_element::<Num>()? {
                    out.push(n);
                }
                Ok(RidgePin::Absolute(FloatOrList::List(out)))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<RidgePin, A::Error> {
                let mut rel: Option<Num> = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "relative" {
                        if rel.is_some() {
                            return Err(serde::de::Error::duplicate_field("relative"));
                        }
                        rel = Some(map.next_value()?);
                    } else {
                        return Err(serde::de::Error::unknown_field(&key, &["relative"]));
                    }
                }
                rel.map(RidgePin::Relative)
                    .ok_or_else(|| serde::de::Error::missing_field("relative"))
            }
        }
        d.deserialize_any(V)
    }
}

/// A pinned `half_space_trees` default limit for a feature omitted from
/// `limits`: a fixed `[lo, hi]` interval (2.1.0's `[0.0, 1.0]`), or `"learned"`
/// (learned from the withheld first window, schema 74's default).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LimitPin {
    Fixed([f64; 2]),
    Learned,
}

impl Serialize for LimitPin {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Fixed(bounds) => bounds.serialize(s),
            Self::Learned => s.serialize_str("learned"),
        }
    }
}

impl<'de> Deserialize<'de> for LimitPin {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = LimitPin;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a [lo, hi] pair or \"learned\"")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<LimitPin, E> {
                if v == "learned" {
                    Ok(LimitPin::Learned)
                } else {
                    Err(E::custom(format!("expected \"learned\", got {v:?}")))
                }
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<LimitPin, A::Error> {
                let lo: f64 = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let hi: f64 = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::invalid_length(3, &self));
                }
                Ok(LimitPin::Fixed([lo, hi]))
            }
        }
        d.deserialize_any(V)
    }
}

/// A pinned `gamma` default for `krls`: an absolute inverse length scale
/// (a number, as 2.1.0 wrote it) or automatic per-feature standardized
/// scaling `{"scale_precision": p}` (the default since schema 74).
#[derive(Debug, Clone, PartialEq)]
pub enum GammaPin {
    Absolute(Num),
    Auto(Num),
}

impl Serialize for GammaPin {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self {
            Self::Absolute(v) => v.serialize(s),
            Self::Auto(p) => {
                let mut m = s.serialize_map(Some(1))?;
                m.serialize_entry("scale_precision", p)?;
                m.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for GammaPin {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = GammaPin;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a gamma number or {\"scale_precision\": number}")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<GammaPin, E> {
                Ok(GammaPin::Absolute(Num(v)))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<GammaPin, E> {
                Ok(GammaPin::Absolute(Num(v as f64)))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<GammaPin, E> {
                Ok(GammaPin::Absolute(Num(v as f64)))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<GammaPin, E> {
                Num::from_word(v)
                    .map(GammaPin::Absolute)
                    .ok_or_else(|| E::custom(format!("expected a gamma number, got {v:?}")))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<GammaPin, A::Error> {
                let mut prec: Option<Num> = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "scale_precision" {
                        if prec.is_some() {
                            return Err(serde::de::Error::duplicate_field("scale_precision"));
                        }
                        prec = Some(map.next_value()?);
                    } else {
                        return Err(serde::de::Error::unknown_field(&key, &["scale_precision"]));
                    }
                }
                prec.map(GammaPin::Auto)
                    .ok_or_else(|| serde::de::Error::missing_field("scale_precision"))
            }
        }
        d.deserialize_any(V)
    }
}

/// A pinned `radius` default on `hoeffding_tree_regressor`: a fixed bucket
/// width (`0.25` in 2.1.0) or `"auto"` (per-feature adaptive `(8 / max_slots) * sd_f`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RadiusPin {
    Fixed(Num),
    Auto,
}

impl Serialize for RadiusPin {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Fixed(n) => n.serialize(s),
            Self::Auto => s.serialize_str("auto"),
        }
    }
}

impl<'de> Deserialize<'de> for RadiusPin {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = RadiusPin;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("radius as a number, or \"auto\"")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<RadiusPin, E> {
                Ok(RadiusPin::Fixed(Num(v)))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<RadiusPin, E> {
                Ok(RadiusPin::Fixed(Num(v as f64)))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<RadiusPin, E> {
                Ok(RadiusPin::Fixed(Num(v as f64)))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<RadiusPin, E> {
                if v == "auto" {
                    return Ok(RadiusPin::Auto);
                }
                Num::from_word(v)
                    .map(RadiusPin::Fixed)
                    .ok_or_else(|| E::custom(format!("expected a number or \"auto\", got {v:?}")))
            }
        }
        d.deserialize_any(V)
    }
}

/// A pinned `iv_floor` default on automatic-bandwidth `rcov`: a fixed
/// fractional floor (`1.0` in 2.1.0 for raw `iv_sparse`, or `0.05` in early
/// schema-74 states) or `"pilot"` (the 2-step Parzen-kernel IV pilot).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IvFloorPin {
    Fixed(Num),
    Pilot,
}

impl Serialize for IvFloorPin {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Fixed(n) => n.serialize(s),
            Self::Pilot => s.serialize_str("pilot"),
        }
    }
}

impl<'de> Deserialize<'de> for IvFloorPin {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = IvFloorPin;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("iv_floor as a number, or \"pilot\"")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<IvFloorPin, E> {
                Ok(IvFloorPin::Fixed(Num(v)))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<IvFloorPin, E> {
                Ok(IvFloorPin::Fixed(Num(v as f64)))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<IvFloorPin, E> {
                Ok(IvFloorPin::Fixed(Num(v as f64)))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<IvFloorPin, E> {
                if v == "pilot" {
                    return Ok(IvFloorPin::Pilot);
                }
                Num::from_word(v)
                    .map(IvFloorPin::Fixed)
                    .ok_or_else(|| E::custom(format!("expected a number or \"pilot\", got {v:?}")))
            }
        }
        d.deserialize_any(V)
    }
}

/// The defaults a spec resolved to, by the spec's own names; each `None`
/// where the spec gives the setting, or it does not apply.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pinned {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_settled_frac: Option<Num>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_error_inflation: Option<Num>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_delta: Option<Num>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_threshold: Option<Span>,
    /// The settings of `drift_kind`'s detector that `drift_options` leaves
    /// out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_options: Option<DriftOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conformal_rate: Option<ConformalRate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conformal_p_window_rows: Option<usize>,
    /// `emit_conformal_p`'s window on a clock column, in clock units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conformal_p_window_span: Option<Num>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resid_autocorr_lag: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub average_eta: Option<AverageEtaPin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch_lm_lags: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub white_interaction_terms: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ljung_box_lags: Option<usize>,
    /// Each diagnostic memory left out, as the multiple of the fit's own
    /// memory it takes ([`Spec::memory_multiple`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_multiples: Option<BTreeMap<String, u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ridge: Option<RidgePin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2: Option<Num>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standardize: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_rate: Option<Num>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power: Option<Num>,
    /// `ew_cov`'s and `ew_class`'s shrinkage target where none is given:
    /// `"diagonal"` (`diag(S)`); 2.1.0 read `"identity"` (`μ I`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shrinkage_target: Option<String>,
    /// `dependence`'s default measures where none are given: `["mi_mm"]`;
    /// 2.1.0 read `["mi"]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measures: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<GammaPin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reg_covar: Option<RegCovar>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<AlphaPin>,
    /// `bandit`'s prior and width scale: `"standardized"` (pooled standardized
    /// context prior, pooled reward-mean centring, and `sigma_hat`-scaled
    /// width); 2.1.0 read `"absolute"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bandit_scale: Option<String>,
    /// `half_space_trees`' range of each feature `limits` leaves out:
    /// `"learned"` in schema 74; `[0.0, 1.0]` in 2.1.0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<BTreeMap<String, LimitPin>>,
    /// The Hoeffding tree classifier's split test: `"class_means"` (2.1.0
    /// read `"hoeffding"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_test: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_precision_prior: Option<Num>,
    /// `bocpd`'s prior mean for a run: `"birth"` (each newborn run centered at
    /// the current level) or `"fixed"` (one mean for every run; 2.1.0 default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_level: Option<String>,
    /// The long-run variances' window under a declared horizon:
    /// `"truncated"`; 2.1.0 read `"bartlett"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hac_kernel: Option<String>,
    /// The noise gate's statistic and warm-up rule: `"bound"`; 2.1.0 read
    /// `"in_sample"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_inflation_form: Option<String>,
    /// The memory `emit_selected` and `emit_averaged` rank a grid's slots
    /// on: the grid's geometric-mean half-life; 2.1.0 read `"own"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_half_life: Option<SelectionMemory>,
    /// `hoeffding_tree_regressor`'s quantization observer bucket radius:
    /// `"auto"` (`(8 / max_slots) * sd_f`); 2.1.0 read `0.25`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<RadiusPin>,
    /// `rcov`'s automatic-bandwidth IV estimator: `"pilot"` (2-step Parzen
    /// kernel pilot); 2.1.0 read raw `iv_sparse` (`1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iv_floor: Option<IvFloorPin>,
    /// The refit of the first rows a `huber` or `sgd(loss = "huber")` spec
    /// that gives no count takes: `"adaptive"` (tried at
    /// each doubling, handed over once its rows settle the fit); 2.1.0 and
    /// 2.2.0 read `"fixed"` (`max(500, 10 · features)` rows, off past 100
    /// features). Schema 75's: a state of 74 holds every other pin and is
    /// given this one at its load ([`pin_released`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refit_rule: Option<String>,
    /// `hoeffding_tree_regressor`'s leaves where the spec gives no
    /// `leaf_prediction`: `"adaptive"` (as the Python builder writes it);
    /// 2.1.0 and 2.2.0 read `"mean"`. Schema 76's: a state of 74 or 75
    /// holds every other pin and is given this one at its load
    /// ([`pin_released`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_prediction: Option<String>,
    /// `"uncounted"` where `max_state_bytes` leaves out the origin a
    /// windowed `marginal` with `lags` keeps ([`Spec::window_origin_bytes`]),
    /// as 2.2.0 and the releases before it did: the group's other parts then
    /// share what they did. A new bank counts it and writes no key; a state
    /// of 75 or earlier is given this one at its load ([`pin_released`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_lags_origin: Option<String>,
    /// `rls`'s prior strength where the spec gives no `delta`: 0, no prior,
    /// or 1 under a `coef_prior`; 2.1.0 and 2.2.0 read 1. Schema 76's: a
    /// state of 74 or 75 holds every other pin and is given this one at its
    /// load ([`pin_released`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rls_delta: Option<Num>,
    /// How far from a break `bocpd`'s nearest run kept may have begun, as a
    /// share of its age: 0.5; every release to 2.4.0 read `"inf"`, the runs
    /// dropped by `prune_below` alone. Schema 78's: a state of 74 to 77 holds
    /// every other pin and is given this one at its load ([`pin_released`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_break_date_error: Option<Num>,
    /// How many standard deviations from the rest a value of `bocpd`'s first
    /// rows may lie and still set the prior's spread: 4; every release to
    /// 2.4.0 read `"inf"`, all of them. Held where the rows set the spread.
    /// Schema 78's, as the key above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_outlier_threshold: Option<Num>,
    /// How `bocpd`'s prior is made under `covariance_type="full"` where the
    /// spec does not give it whole: `"shrunk"` ([`rheon_core::BocpdStart`]);
    /// every release to 2.4.0 read `"sample"`. Schema 78's, as the key above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bocpd_start: Option<String>,
    /// `pa`'s and, under `"epsilon_insensitive"`, `sgd`'s
    /// `eps_outlier_threshold` where the spec gives none. Schema 78's: the
    /// releases before it held no far target in the spread, so a state of 77
    /// or earlier is given `inf` at its load ([`pin_released`]), for the
    /// groups it has not met. Those it holds say it themselves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps_outlier_threshold: Option<Num>,
    /// `sgd`'s `start_outlier_threshold` under `"quantile"` and
    /// `"epsilon_insensitive"` with an intercept, where the spec gives none.
    /// Schema 78's, as the one above: the releases before it started at the
    /// mean of the first rows, which is `inf`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_outlier_threshold: Option<Num>,
    /// `"features"` where `outlier_threshold` judges a row's features alone
    /// under a model whose targets a new bank judges too
    /// ([`ModelKind::target_part_since_78`]), as 2.4.0 did. A new bank writes
    /// no key; a state of 77 is given this one at its load
    /// ([`pin_released`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outlier_parts: Option<String>,
}

/// Every key of [`Pinned`], as it is written.
pub const PINNED_KEYS: [&str; 46] = [
    "min_settled_frac",
    "max_error_inflation",
    "drift_kind",
    "drift_delta",
    "drift_threshold",
    "drift_options",
    "conformal_rate",
    "conformal_p_window_rows",
    "conformal_p_window_span",
    "resid_autocorr_lag",
    "average_eta",
    "arch_lm_lags",
    "white_interaction_terms",
    "ljung_box_lags",
    "memory_multiples",
    "ridge",
    "l2",
    "standardize",
    "schedule",
    "learning_rate",
    "power",
    "shrinkage_target",
    "measures",
    "gamma",
    "reg_covar",
    "alpha",
    "bandit_scale",
    "limits",
    "split_test",
    "mean_precision_prior",
    "prior_level",
    "hac_kernel",
    "error_inflation_form",
    "selection_half_life",
    "radius",
    "iv_floor",
    "refit_rule",
    "leaf_prediction",
    "window_lags_origin",
    "rls_delta",
    "max_break_date_error",
    "warm_outlier_threshold",
    "bocpd_start",
    "eps_outlier_threshold",
    "start_outlier_threshold",
    "outlier_parts",
];

/// Every key but the two a spec can give in part (`drift_options` and
/// `limits`, merged setting by setting): its name, the spec's own value and
/// where a comparison writes the pin, and its default.
macro_rules! plain_keys {
    ($m:ident) => {
        $m!(
            min_settled_frac,
            ex_min_settled_frac,
            put_min_settled_frac,
            d_min_settled_frac
        );
        $m!(
            max_error_inflation,
            ex_max_error_inflation,
            put_max_error_inflation,
            d_max_error_inflation
        );
        $m!(drift_kind, ex_drift_kind, put_drift_kind, d_drift_kind);
        $m!(drift_delta, ex_drift_delta, put_drift_delta, d_drift_delta);
        $m!(
            drift_threshold,
            ex_drift_threshold,
            put_drift_threshold,
            d_drift_threshold
        );
        $m!(
            conformal_rate,
            ex_conformal_rate,
            put_conformal_rate,
            d_conformal_rate
        );
        $m!(
            conformal_p_window_rows,
            ex_conformal_p_window_rows,
            put_conformal_p_window_rows,
            d_conformal_p_window_rows
        );
        $m!(
            conformal_p_window_span,
            ex_none,
            put_none,
            d_conformal_p_window_span
        );
        $m!(
            resid_autocorr_lag,
            ex_resid_autocorr_lag,
            put_resid_autocorr_lag,
            d_resid_autocorr_lag
        );
        $m!(
            selection_half_life,
            ex_selection_half_life,
            put_selection_half_life,
            d_selection_half_life
        );
        $m!(average_eta, ex_average_eta, put_average_eta, d_average_eta);
        $m!(
            arch_lm_lags,
            ex_arch_lm_lags,
            put_arch_lm_lags,
            d_arch_lm_lags
        );
        $m!(
            white_interaction_terms,
            ex_white_interaction_terms,
            put_white_interaction_terms,
            d_white_interaction_terms
        );
        $m!(
            ljung_box_lags,
            ex_ljung_box_lags,
            put_ljung_box_lags,
            d_ljung_box_lags
        );
        $m!(memory_multiples, ex_none, put_none, d_memory_multiples);
        $m!(ridge, ex_ridge, put_ridge, d_ridge);
        $m!(l2, ex_l2, put_l2, d_l2);
        $m!(standardize, ex_standardize, put_standardize, d_standardize);
        // `schedule` before `learning_rate` and `power`, which read it.
        $m!(schedule, ex_schedule, put_schedule, d_schedule);
        $m!(
            learning_rate,
            ex_learning_rate,
            put_learning_rate,
            d_learning_rate
        );
        $m!(power, ex_power, put_power, d_power);
        $m!(
            shrinkage_target,
            ex_shrinkage_target,
            put_shrinkage_target,
            d_shrinkage_target
        );
        $m!(measures, ex_measures, put_measures, d_measures);
        $m!(gamma, ex_gamma, put_gamma, d_gamma);
        $m!(reg_covar, ex_reg_covar, put_reg_covar, d_reg_covar);
        $m!(alpha, ex_alpha, put_alpha, d_alpha);
        $m!(bandit_scale, ex_none, put_none, d_bandit_scale);
        $m!(split_test, ex_split_test, put_split_test, d_split_test);
        $m!(
            mean_precision_prior,
            ex_mean_precision_prior,
            put_mean_precision_prior,
            d_mean_precision_prior
        );
        $m!(prior_level, ex_prior_level, put_prior_level, d_prior_level);
        $m!(hac_kernel, ex_hac_kernel, put_hac_kernel, d_hac_kernel);
        $m!(
            error_inflation_form,
            ex_error_inflation_form,
            put_error_inflation_form,
            d_error_inflation_form
        );
        $m!(radius, ex_radius, put_radius, d_radius);
        $m!(iv_floor, ex_iv_floor, put_iv_floor, d_iv_floor);
        $m!(refit_rule, ex_none, put_none, d_refit_rule);
        $m!(
            leaf_prediction,
            ex_leaf_prediction,
            put_leaf_prediction,
            d_leaf_prediction
        );
        $m!(window_lags_origin, ex_none, put_none, d_window_lags_origin);
        $m!(rls_delta, ex_rls_delta, put_rls_delta, d_rls_delta);
        $m!(
            max_break_date_error,
            ex_max_break_date_error,
            put_max_break_date_error,
            d_max_break_date_error
        );
        $m!(
            warm_outlier_threshold,
            ex_warm_outlier_threshold,
            put_warm_outlier_threshold,
            d_warm_outlier_threshold
        );
        $m!(bocpd_start, ex_none, put_none, d_bocpd_start);
        $m!(
            eps_outlier_threshold,
            ex_eps_outlier_threshold,
            put_eps_outlier_threshold,
            d_eps_outlier_threshold
        );
        $m!(
            start_outlier_threshold,
            ex_start_outlier_threshold,
            put_start_outlier_threshold,
            d_start_outlier_threshold
        );
        $m!(outlier_parts, ex_none, put_none, d_outlier_parts);
    };
}

/// A default as the code sets it: `v`, or under `cfg(test)` the value a
/// test put in its place ([`with_code_defaults`]), so a test can move a
/// default the way a later release would and watch what a saved bank does.
pub(crate) fn code(key: &str, v: f64) -> f64 {
    #[cfg(test)]
    {
        // Taken and put back, a `Cell`, so no thread-local is borrowed.
        let moved = CODE.take();
        let x = moved.iter().find(|(k, _)| *k == key).map(|e| e.1);
        CODE.set(moved);
        if let Some(x) = x {
            return x;
        }
    }
    let _ = key;
    v
}

#[cfg(test)]
thread_local! {
    static CODE: std::cell::Cell<Vec<(&'static str, f64)>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Run `f` with the code's defaults at `moved` in place of their own.
#[cfg(test)]
pub(crate) fn with_code_defaults<R>(moved: &[(&'static str, f64)], f: impl FnOnce() -> R) -> R {
    CODE.set(moved.to_vec());
    let out = f();
    CODE.take();
    out
}

/// `spec` with each pin spelled out as the setting it stands for, and no
/// pins: what two specs are compared as at a load.
pub(crate) fn canonical(mut spec: Spec) -> Spec {
    if let Some(p) = spec.pinned.take() {
        let p = *p;
        macro_rules! spell {
            ($k:ident, $ex:ident, $put:ident, $d:ident) => {
                if typed(|p| &p.$k, spec.$ex()).is_none()
                    && let Some(v) = p.$k
                {
                    spec.$put(v);
                }
            };
        }
        plain_keys!(spell);
        if let Some(o) = p.drift_options {
            merge_options(spec.drift_options.get_or_insert_default(), &o);
        }
        if let (ModelKind::HalfSpaceTrees(h), Some(given)) = (&mut spec.model, p.limits) {
            for (f, v) in given {
                if let LimitPin::Fixed(bounds) = v {
                    h.limits.get_or_insert_default().entry(f).or_insert(bounds);
                }
            }
        }
    }
    if let ModelKind::HalfSpaceTrees(h) = &mut spec.model
        && h.limits.as_ref().is_some_and(BTreeMap::is_empty)
    {
        h.limits = None;
    }
    // `false_alarm_rate` is an equivalent way to set the concrete threshold,
    // `alpha` or `delta`; expand it so spelling either form compares equal.
    let kind = spec.drift_kind_or_default();
    if let Some(ref mut o) = spec.drift_options
        && let Some(r) = o.false_alarm_rate.take()
    {
        match kind {
            Some(DriftKind::PageHinkley) if spec.drift_threshold.is_none() => {
                let delta = spec.drift_delta.unwrap_or(0.5);
                let cap = o.cap.map_or(rheon_core::DEFAULT_PAGE_HINKLEY_CAP, |n| n.0);
                if let Some(h) = rheon_core::page_hinkley_threshold(r, delta, cap) {
                    spec.drift_threshold = Some(Span::Units(h));
                }
            }
            Some(DriftKind::Cusum) if spec.drift_threshold.is_none() => {
                let delta = spec.drift_delta.unwrap_or(0.5);
                if let Some(h) = rheon_core::cusum_threshold(r, delta) {
                    spec.drift_threshold = Some(Span::Units(h));
                }
            }
            Some(DriftKind::Kswin) if o.alpha.is_none() => o.alpha = Some(r),
            Some(DriftKind::Adwin) if o.delta.is_none() => o.delta = Some(r),
            _ => {}
        }
        if *o == DriftOptions::default() {
            spec.drift_options = None;
        }
    }
    // `min_effect_size` derives KSWIN's `stat_size` (and `window_rows` when
    // left out); expand it so spelling either form compares equal.
    if let Some(ref mut o) = spec.drift_options
        && kind == Some(DriftKind::Kswin)
        && let Some(d) = o.min_effect_size.take()
    {
        if o.stat_size.is_none() {
            let alpha = o
                .alpha
                .unwrap_or(rheon_core::DEFAULT_DRIFT_FALSE_ALARM_RATE);
            let r = rheon_core::kswin_stat_size(alpha, d);
            o.stat_size = Some(r as u64);
            if o.window_rows.is_none() {
                o.window_rows = Some(rheon_core::kswin_window_size(r) as u64);
            }
        }
        if *o == DriftOptions::default() {
            spec.drift_options = None;
        }
    }
    spec
}

/// `v`, its type read off the pin it stands for (a key with no setting of
/// the spec's own gives `None` of any type).
fn typed<T>(_: fn(&Pinned) -> &Option<T>, v: Option<T>) -> Option<T> {
    v
}

/// Every field of [`DriftOptions`], named once: `$m!(a, b, ..)`.
/// [`every_drift_option_is_listed`] fails to compile when a field is added
/// and not listed here.
macro_rules! drift_option_fields {
    ($m:ident) => {
        $m!(
            cap,
            false_alarm_rate,
            delta,
            scan_every_rows,
            max_buckets,
            min_window_length,
            grace_period,
            max_width,
            range,
            restart,
            max_state_bytes,
            error_above,
            error_above_sigma,
            warm_start,
            drift_sigmas,
            beta,
            autocorr_adjust,
            alpha,
            min_effect_size,
            window_rows,
            stat_size,
            seed,
            river_clock,
            river_window_size,
            river_drift_threshold
        )
    };
}

#[cfg(test)]
#[allow(dead_code)]
fn every_drift_option_is_listed(o: DriftOptions) {
    macro_rules! all {
        ($($f:ident),*) => { let DriftOptions { $($f: _),* } = o; };
    }
    drift_option_fields!(all);
}

/// Fill each setting of `o` left out from `from`.
pub(super) fn merge_options(o: &mut DriftOptions, from: &DriftOptions) {
    macro_rules! fill {
        ($($f:ident),*) => { $( if o.$f.is_none() { o.$f.clone_from(&from.$f); } )* };
    }
    drift_option_fields!(fill);
}

/// Drop from `o` each setting `given` gives.
fn without(mut o: DriftOptions, given: Option<&DriftOptions>) -> Option<DriftOptions> {
    if let Some(g) = given {
        macro_rules! drop_given {
            ($($f:ident),*) => { $( if g.$f.is_some() { o.$f = None; } )* };
        }
        drift_option_fields!(drop_given);
    }
    (o != DriftOptions::default()).then_some(o)
}

/// Pin the defaults 2.1.0 resolved on each spec of a state saved before
/// schema 74, which holds none: the state goes on as it was saved whatever
/// the code's defaults have become. A spec of `ftrl` then wrote its
/// `standardize` at its default, `false`, and a spec of `sgd` wrote its
/// `schedule` at its default, `"constant"`, as if given; each is read as
/// left out, as the spec that wrote it left it.
pub(crate) fn pin_released(specs: &mut [Spec], schema: u32) {
    if schema >= PINNED_FROM_SCHEMA {
        // A state of schema 74 (a development build before 2.2.0) holds every
        // pin but those added since, which it resolved as 2.1.0 did.
        if schema < REFIT_PINNED_FROM_SCHEMA {
            for s in specs.iter_mut() {
                s.pin_refit_rule(Era::Released);
            }
        }
        // One of 74 or 75 (2.2.0) wrote no form for `rls`'s and `kalman`'s
        // gate, which read their released forms (PLAN 763).
        if schema < GATE_FORM_PINNED_FROM_SCHEMA {
            for s in specs.iter_mut() {
                s.pin_gate_form(Era::Released);
            }
        }
        // Nor `hoeffding_tree_regressor`'s leaves, which were means.
        if schema < LEAF_PREDICTION_PINNED_FROM_SCHEMA {
            for s in specs.iter_mut() {
                s.pin_leaf_prediction(Era::Released);
            }
        }
        // Nor counted the origin a windowed `marginal`'s lags keep.
        if schema < WINDOW_LAGS_ORIGIN_PINNED_FROM_SCHEMA {
            for s in specs.iter_mut() {
                s.pin_window_lags_origin();
            }
        }
        // Nor `rls`'s prior, which was one row.
        if schema < RLS_DELTA_PINNED_FROM_SCHEMA {
            for s in specs.iter_mut() {
                s.pin_rls_delta(Era::Released);
            }
        }
        // Nor `bocpd`'s runs kept too light for `prune_below`: it kept none.
        // Nor the rules of its prior from the first rows.
        if schema < BREAK_DATE_PINNED_FROM_SCHEMA {
            for s in specs.iter_mut() {
                s.pin_max_break_date_error(Era::Released);
                s.pin_bocpd_prior(Era::Released);
            }
        }
        // Nor held a far target in a tube's spread, nor judged such a model's
        // targets under `outlier_threshold`; and `sgd`'s sign-valued losses
        // started at their first rows' mean.
        if schema < TUBE_PINNED_FROM_SCHEMA {
            for s in specs.iter_mut() {
                s.pin_tube(Era::Released);
            }
        }
        return;
    }
    for s in specs {
        match &mut s.model {
            ModelKind::Ftrl { standardize, .. } if *standardize == Some(false) => {
                *standardize = None;
            }
            ModelKind::Sgd { schedule, .. } if schedule.as_deref() == Some("constant") => {
                *schedule = None;
            }
            _ => {}
        }
        s.pin(Era::Released);
    }
}

/// The caller's specs `given` for a state saved under `file`, each
/// [`Spec::aligned`] to its own; a list of another length is left as it
/// is, for the comparison to refuse.
pub(crate) fn aligned(given: Vec<Spec>, file: &[Spec]) -> Vec<Spec> {
    if given.len() != file.len() {
        return given;
    }
    given.iter().zip(file).map(|(g, f)| g.aligned(f)).collect()
}

/// The schema from which a saved spec holds its pins.
pub(crate) const PINNED_FROM_SCHEMA: u32 = 74;

/// The schema from which a saved spec holds its `refit_rule` pin: a state
/// of 74 (2.2.0) resolved the refit of the first rows as 2.1.0 did.
pub(crate) const REFIT_PINNED_FROM_SCHEMA: u32 = 75;

const _: () = assert!(rheon_core::SCHEMA_VERSION >= REFIT_PINNED_FROM_SCHEMA);

/// The schema from which a saved `rls` or `kalman` spec holds its gate's
/// `error_inflation_form` pin: one of 74 or 75 (2.2.0) read the in-sample
/// form on `rls` and the per-row form on `kalman`, with the gate off by
/// default (its `max_error_inflation` pin, `inf`, it holds).
pub(crate) const GATE_FORM_PINNED_FROM_SCHEMA: u32 = 76;

const _: () = assert!(rheon_core::SCHEMA_VERSION >= GATE_FORM_PINNED_FROM_SCHEMA);

/// The schema from which a saved `hoeffding_tree_regressor` spec holds its
/// `leaf_prediction` pin: 74 and 75 (2.2.0) read mean leaves where the spec
/// gave none.
pub(crate) const LEAF_PREDICTION_PINNED_FROM_SCHEMA: u32 = 76;

const _: () = assert!(rheon_core::SCHEMA_VERSION >= LEAF_PREDICTION_PINNED_FROM_SCHEMA);

/// The schema from which a windowed `marginal`'s cap counts the origin its
/// lags keep: a state of 75 (2.2.0) or earlier goes on without it (PLAN
/// 1062).
pub(crate) const WINDOW_LAGS_ORIGIN_PINNED_FROM_SCHEMA: u32 = 76;

const _: () = assert!(rheon_core::SCHEMA_VERSION >= WINDOW_LAGS_ORIGIN_PINNED_FROM_SCHEMA);

/// The schema from which a bank writes the `rls_delta` pin: 74 and 75
/// (2.2.0) read a prior of one row where the spec gave no `delta`.
pub(crate) const RLS_DELTA_PINNED_FROM_SCHEMA: u32 = 76;

const _: () = assert!(rheon_core::SCHEMA_VERSION >= RLS_DELTA_PINNED_FROM_SCHEMA);

/// The schema from which a saved `bocpd` spec holds its `max_break_date_error`,
/// `warm_outlier_threshold` and `bocpd_start` pins: one of 74 to 77 (2.2.0 to
/// 2.4.0) dropped runs by `prune_below` alone, and its prior was the first
/// rows' own sample mean and covariance.
pub(crate) const BREAK_DATE_PINNED_FROM_SCHEMA: u32 = 78;

const _: () = assert!(rheon_core::SCHEMA_VERSION >= BREAK_DATE_PINNED_FROM_SCHEMA);

/// The schema from which a bank writes the `eps_outlier_threshold` and
/// `start_outlier_threshold` pins, and from which `outlier_threshold` judges
/// the targets of `sgd` under `"epsilon_insensitive"`: 77 (2.4.0) and the
/// schemas before it held no far target, started at the first rows' mean and
/// judged the features alone.
pub(crate) const TUBE_PINNED_FROM_SCHEMA: u32 = 78;

const _: () = assert!(rheon_core::SCHEMA_VERSION >= TUBE_PINNED_FROM_SCHEMA);

const _: () = assert!(rheon_core::SCHEMA_VERSION >= PINNED_FROM_SCHEMA);

impl Spec {
    /// The pins, where the spec holds any.
    pub(crate) fn pins(&self) -> Option<&Pinned> {
        self.pinned.as_deref()
    }

    /// Pin each default this spec leaves out at the code's value, keeping
    /// any pin it holds already. Part of [`Spec::fill_defaults`].
    pub fn pin_defaults(&mut self) {
        self.pin(Era::Current);
    }

    /// Pin `refit_rule` at `era`'s value where the spec leaves the refit's
    /// count out and holds no pin of it.
    pub(crate) fn pin_refit_rule(&mut self, era: Era) {
        if self.pins().is_none_or(|p| p.refit_rule.is_none())
            && let Some(v) = self.d_refit_rule(era)
        {
            self.pinned.get_or_insert_default().refit_rule = Some(v);
        }
    }

    /// Pin `error_inflation_form` at `era`'s value on an `rls` or `kalman`
    /// spec that leaves it out and holds no pin of it.
    pub(crate) fn pin_gate_form(&mut self, era: Era) {
        if matches!(self.model, ModelKind::Rls { .. } | ModelKind::Kalman { .. })
            && self.error_inflation_form.is_none()
            && self.pins().is_none_or(|p| p.error_inflation_form.is_none())
            && let Some(v) = self.d_error_inflation_form(era)
        {
            self.pinned.get_or_insert_default().error_inflation_form = Some(v);
        }
    }

    /// Pin `leaf_prediction` at `era`'s value on a `hoeffding_tree_regressor`
    /// spec that leaves it out and holds no pin of it.
    pub(crate) fn pin_leaf_prediction(&mut self, era: Era) {
        if self.ex_leaf_prediction().is_none()
            && self.pins().is_none_or(|p| p.leaf_prediction.is_none())
            && let Some(v) = self.d_leaf_prediction(era)
        {
            self.pinned.get_or_insert_default().leaf_prediction = Some(v);
        }
    }

    /// Pin `window_lags_origin` on a windowed `marginal` with `lags`.
    fn pin_window_lags_origin(&mut self) {
        if let Some(v) = self.d_window_lags_origin(Era::Released) {
            self.pinned.get_or_insert_default().window_lags_origin = Some(v);
        }
    }

    /// Whether the group's cap leaves out the origin's bytes, as it did where
    /// the state was saved.
    pub(crate) fn window_origin_uncounted(&self) -> bool {
        self.pins().is_some_and(|p| p.window_lags_origin.is_some())
    }

    /// Pin `rls_delta` at `era`'s value on an `rls` spec that leaves `delta`
    /// out and holds no pin of it.
    pub(crate) fn pin_rls_delta(&mut self, era: Era) {
        if self.ex_rls_delta().is_none()
            && self.pins().is_none_or(|p| p.rls_delta.is_none())
            && let Some(v) = self.d_rls_delta(era)
        {
            self.pinned.get_or_insert_default().rls_delta = Some(v);
        }
    }

    /// Pin `warm_outlier_threshold` and `bocpd_start` at `era`'s values on a
    /// `bocpd` spec that leaves them out, where they apply, and holds no pin.
    fn pin_bocpd_prior(&mut self, era: Era) {
        if self.ex_warm_outlier_threshold().is_none()
            && self
                .pins()
                .is_none_or(|p| p.warm_outlier_threshold.is_none())
            && let Some(v) = self.d_warm_outlier_threshold(era)
        {
            self.pinned.get_or_insert_default().warm_outlier_threshold = Some(v);
        }
        if self.pins().is_none_or(|p| p.bocpd_start.is_none())
            && let Some(v) = self.d_bocpd_start(era)
        {
            self.pinned.get_or_insert_default().bocpd_start = Some(v);
        }
    }

    /// Pin `max_break_date_error` at `era`'s value on a `bocpd` spec that
    /// leaves it out and holds no pin of it.
    fn pin_max_break_date_error(&mut self, era: Era) {
        if self.ex_max_break_date_error().is_none()
            && self.pins().is_none_or(|p| p.max_break_date_error.is_none())
            && let Some(v) = self.d_max_break_date_error(era)
        {
            self.pinned.get_or_insert_default().max_break_date_error = Some(v);
        }
    }

    /// Pin `eps_outlier_threshold` and `outlier_parts` at `era`'s values on a
    /// spec whose model draws a tube, and `start_outlier_threshold` on one
    /// whose intercept has such a start, each where the spec leaves it out
    /// and holds no pin of it.
    pub(crate) fn pin_tube(&mut self, era: Era) {
        if self.ex_eps_outlier_threshold().is_none()
            && self
                .pins()
                .is_none_or(|p| p.eps_outlier_threshold.is_none())
            && let Some(v) = self.d_eps_outlier_threshold(era)
        {
            self.pinned.get_or_insert_default().eps_outlier_threshold = Some(v);
        }
        if self.ex_start_outlier_threshold().is_none()
            && self
                .pins()
                .is_none_or(|p| p.start_outlier_threshold.is_none())
            && let Some(v) = self.d_start_outlier_threshold(era)
        {
            self.pinned.get_or_insert_default().start_outlier_threshold = Some(v);
        }
        if let Some(v) = self.d_outlier_parts(era) {
            self.pinned.get_or_insert_default().outlier_parts = Some(v);
        }
    }

    /// Whether `outlier_threshold` judges the features alone by this spec's
    /// pin, as where its state was saved.
    pub(crate) fn outlier_features_only(&self) -> bool {
        self.pins().is_some_and(|p| p.outlier_parts.is_some())
    }

    /// Whether the spec's default refit of the first rows is the fixed
    /// count the releases before 2.2.0 resolved (its `refit_rule` pin), not the
    /// adaptive rule.
    pub(crate) fn refit_fixed(&self) -> bool {
        self.pins()
            .and_then(|p| p.refit_rule.as_deref())
            .is_some_and(|r| r == "fixed")
    }

    pub(crate) fn pin(&mut self, era: Era) {
        // Key by key, so a default read off another (a threshold off the
        // detector) reads that one's pin.
        macro_rules! pin_one {
            ($k:ident, $ex:ident, $put:ident, $d:ident) => {
                if typed(|p| &p.$k, self.$ex()).is_none()
                    && self.pins().is_none_or(|p| p.$k.is_none())
                    && let Some(v) = self.$d(era)
                {
                    self.pinned.get_or_insert_default().$k = Some(v);
                }
            };
        }
        plain_keys!(pin_one);
        if self.pins().is_none_or(|p| p.drift_options.is_none())
            && let Some(o) = self.d_drift_options(era)
            && let Some(o) = without(o, self.drift_options.as_ref())
        {
            self.pinned.get_or_insert_default().drift_options = Some(o);
        }
        if self.pins().is_none_or(|p| p.limits.is_none())
            && let Some(l) = self.d_limits(era)
        {
            self.pinned.get_or_insert_default().limits = Some(l);
        }
        if self.pins().is_some_and(|p| *p == Pinned::default()) {
            self.pinned = None;
        }
    }

    /// This spec, given as a caller's for a state saved under `file`, with
    /// the file's pins, and the file's own value of each setting this spec
    /// leaves out: what it runs with.
    pub(crate) fn aligned(&self, file: &Spec) -> Spec {
        let mut s = self.clone();
        let mut p = file.pins().cloned().unwrap_or_default();
        macro_rules! take {
            ($k:ident, $ex:ident, $put:ident, $d:ident) => {
                if typed(|p| &p.$k, s.$ex()).is_some() {
                    p.$k = None;
                } else if let Some(v) = file.$ex() {
                    p.$k = Some(v);
                }
            };
        }
        plain_keys!(take);
        let s_far = s.drift_options.as_ref().and_then(|o| o.false_alarm_rate);
        let s_mes = s.drift_options.as_ref().and_then(|o| o.min_effect_size);
        let kind = s.drift_kind_or_default();
        if s_far.is_some() && kind.is_some_and(DriftKind::clocked) {
            p.drift_threshold = None;
        }
        if s.has_matrix_shrinkage_target() {
            p.shrinkage_target = None;
        }
        let mut o = file.drift_options.clone().unwrap_or_default();
        if let Some(from) = &p.drift_options {
            merge_options(&mut o, from);
        }
        if let Some(r) = o.false_alarm_rate.take() {
            match kind {
                Some(DriftKind::Kswin) if o.alpha.is_none() => o.alpha = Some(r),
                Some(DriftKind::Adwin) if o.delta.is_none() => o.delta = Some(r),
                _ => {}
            }
        }
        if let Some(d) = o.min_effect_size.take()
            && kind == Some(DriftKind::Kswin)
            && o.stat_size.is_none()
        {
            let alpha = o
                .alpha
                .unwrap_or(rheon_core::DEFAULT_DRIFT_FALSE_ALARM_RATE);
            o.stat_size = Some(rheon_core::kswin_stat_size(alpha, d) as u64);
        }
        if s_far.is_some() {
            match kind {
                Some(DriftKind::Kswin) => o.alpha = None,
                Some(DriftKind::Adwin) => o.delta = None,
                _ => {}
            }
        }
        if s_mes.is_some() && kind == Some(DriftKind::Kswin) {
            o.stat_size = None;
        }
        p.drift_options = without(o, s.drift_options.as_ref());
        if let (ModelKind::HalfSpaceTrees(mine), ModelKind::HalfSpaceTrees(theirs)) =
            (&s.model, &file.model)
        {
            let mut l: BTreeMap<String, LimitPin> = theirs
                .limits
                .iter()
                .flatten()
                .map(|(f, &v)| (f.clone(), LimitPin::Fixed(v)))
                .collect();
            for (f, v) in p.limits.take().unwrap_or_default() {
                l.entry(f).or_insert(v);
            }
            if let Some(given) = &mine.limits {
                l.retain(|f, _| !given.contains_key(f));
            }
            p.limits = (!l.is_empty()).then_some(l);
        }
        s.pinned = (p != Pinned::default()).then(|| Box::new(p));
        s
    }

    /// Each setting this spec takes from a pin where the code's default is
    /// now another: what a load says.
    pub(crate) fn moved_defaults(&self) -> Vec<String> {
        let Some(held) = self.pins() else {
            return Vec::new();
        };
        let mut now = self.clone();
        now.pinned = None;
        now.pin_defaults();
        let (held, now) = (
            serde_json::to_value(held).unwrap_or_default(),
            serde_json::to_value(now.pins().cloned().unwrap_or_default()).unwrap_or_default(),
        );
        let (Some(held), Some(now)) = (held.as_object(), now.as_object()) else {
            return Vec::new();
        };
        // A key a new bank writes none of has no value to compare with.
        let narrower = self.outlier_features_only().then(|| {
            format!(
                "spec {:?}: outlier_threshold goes on judging the features alone, as where its \
                 state was saved; a new bank of this spec judges the targets too.",
                self.name
            )
        });
        held.iter()
            .filter_map(|(k, v)| {
                let n = now.get(k)?;
                (n != v).then(|| self.moved_default_note(k, v, n))
            })
            .chain(narrower)
            .collect()
    }

    /// The load notice for one pin key `key` whose saved value `saved`
    /// differs from a new bank's default `current`.
    ///
    /// Pins that have no user-facing spec keyword describe what stays as the
    /// saved file had it without naming a nonexistent setting; `rls`'s prior
    /// pin (`rls_delta`) names its real keyword `delta`.
    fn moved_default_note(
        &self,
        key: &str,
        saved: &serde_json::Value,
        current: &serde_json::Value,
    ) -> String {
        let internal = match key {
            "conformal_p_window_span" => Some("the default conformal p-value window span"),
            "memory_multiples" => Some("the default diagnostic memory scaling"),
            "bandit_scale" => Some("the bandit's prior and width scaling"),
            "refit_rule" => Some("the initial refit rule"),
            "window_lags_origin" => Some("the windowed-lags state-cap accounting"),
            "bocpd_start" => Some("the rule that makes the full covariance's prior"),
            "outlier_parts" => Some("what outlier_threshold judges"),
            _ => None,
        };
        if let Some(what) = internal {
            return format!(
                "spec {:?}: {what} stays at {saved}, as its state was saved; a \
                 new bank of this spec takes {current}.",
                self.name
            );
        }
        // A spec that asks a file for another value of these is refused at the
        // load, so the notice names what does get the new one.
        if matches!(
            key,
            "eps_outlier_threshold"
                | "start_outlier_threshold"
                | "max_break_date_error"
                | "warm_outlier_threshold"
        ) {
            return format!(
                "spec {:?}: {key} goes on at {saved}, the value its state was saved with; a \
                 new bank of this spec takes {current}. To get it, fit a new bank.",
                self.name
            );
        }
        let (setting, where_) = match key {
            "rls_delta" if matches!(self.model, ModelKind::Rls { .. }) => ("delta", "the spec"),
            "rls_delta" => ("delta", "the base rls spec"),
            _ => (key, "the spec"),
        };
        format!(
            "spec {:?}: {setting} goes on at {saved}, the value its state was saved with; a \
             new bank of this spec takes {current}. Give {setting} in {where_} to choose.",
            self.name
        )
    }

    // The spec's own value of each key, where it gives one.

    fn ex_none<T>(&self) -> Option<T> {
        None
    }

    fn put_none<T>(&mut self, _: T) {}

    fn ex_min_settled_frac(&self) -> Option<Num> {
        self.min_settled_frac
    }

    fn put_min_settled_frac(&mut self, v: Num) {
        self.min_settled_frac = Some(v);
    }

    fn ex_max_error_inflation(&self) -> Option<Num> {
        self.max_error_inflation
    }

    fn put_max_error_inflation(&mut self, v: Num) {
        self.max_error_inflation = Some(v);
    }

    fn ex_drift_kind(&self) -> Option<String> {
        self.drift_kind.clone()
    }

    fn put_drift_kind(&mut self, v: String) {
        self.drift_kind = Some(v);
    }

    fn ex_drift_delta(&self) -> Option<Num> {
        self.drift_delta.map(Num)
    }

    fn put_drift_delta(&mut self, v: Num) {
        self.drift_delta = Some(v.0);
    }

    fn ex_drift_threshold(&self) -> Option<Span> {
        self.drift_threshold.clone()
    }

    fn put_drift_threshold(&mut self, v: Span) {
        self.drift_threshold = Some(v);
    }

    fn ex_conformal_rate(&self) -> Option<ConformalRate> {
        self.conformal_rate
    }

    fn put_conformal_rate(&mut self, v: ConformalRate) {
        self.conformal_rate = Some(v);
    }

    fn ex_conformal_p_window_rows(&self) -> Option<usize> {
        self.conformal_p_window_rows
    }

    fn put_conformal_p_window_rows(&mut self, v: usize) {
        self.conformal_p_window_rows = Some(v);
    }

    fn ex_resid_autocorr_lag(&self) -> Option<usize> {
        self.resid_autocorr_lag
    }

    fn put_resid_autocorr_lag(&mut self, v: usize) {
        self.resid_autocorr_lag = Some(v);
    }

    fn ex_average_eta(&self) -> Option<AverageEtaPin> {
        self.average_eta.map(AverageEtaPin::Fixed)
    }

    fn put_average_eta(&mut self, v: AverageEtaPin) {
        if let AverageEtaPin::Fixed(n) = v {
            self.average_eta = Some(n);
        }
    }

    fn ex_arch_lm_lags(&self) -> Option<usize> {
        self.arch_lm_lags
    }

    fn put_arch_lm_lags(&mut self, v: usize) {
        self.arch_lm_lags = Some(v);
    }

    fn ex_white_interaction_terms(&self) -> Option<bool> {
        self.white_interaction_terms
    }

    fn put_white_interaction_terms(&mut self, v: bool) {
        self.white_interaction_terms = Some(v);
    }

    fn ex_ljung_box_lags(&self) -> Option<usize> {
        self.ljung_box_lags
    }

    fn put_ljung_box_lags(&mut self, v: usize) {
        self.ljung_box_lags = Some(v);
    }

    fn ex_ridge(&self) -> Option<RidgePin> {
        match &self.model {
            ModelKind::EwRidge {
                ridge,
                ridge_factor,
                ..
            } => {
                if let Some(r) = ridge {
                    Some(RidgePin::Absolute(r.clone()))
                } else {
                    ridge_factor.map(|rf| RidgePin::Relative(Num(rf)))
                }
            }
            ModelKind::Huber {
                ridge,
                ridge_factor,
                ..
            }
            | ModelKind::Quantile {
                ridge,
                ridge_factor,
                ..
            } => {
                if let Some(r) = ridge {
                    Some(RidgePin::Absolute(FloatOrList::Float(Num(*r))))
                } else {
                    ridge_factor.map(|rf| RidgePin::Relative(Num(rf)))
                }
            }
            ModelKind::Expectile { ridge, .. } => {
                ridge.map(|r| RidgePin::Absolute(FloatOrList::Float(Num(r))))
            }
            _ => None,
        }
    }

    fn put_ridge(&mut self, v: RidgePin) {
        match (&mut self.model, v) {
            (ModelKind::EwRidge { ridge, .. }, RidgePin::Absolute(r)) => *ridge = Some(r),
            (ModelKind::EwRidge { ridge_factor, .. }, RidgePin::Relative(n)) => {
                *ridge_factor = Some(n.0);
            }
            (
                ModelKind::Huber { ridge, .. }
                | ModelKind::Quantile { ridge, .. }
                | ModelKind::Expectile { ridge, .. },
                RidgePin::Absolute(FloatOrList::Float(r)),
            ) => *ridge = Some(r.0),
            (
                ModelKind::Huber { ridge_factor, .. } | ModelKind::Quantile { ridge_factor, .. },
                RidgePin::Relative(n),
            ) => *ridge_factor = Some(n.0),
            _ => {}
        }
    }

    fn ex_l2(&self) -> Option<Num> {
        match &self.model {
            ModelKind::Ftrl { l2, .. } => l2.map(Num),
            _ => None,
        }
    }

    fn put_l2(&mut self, v: Num) {
        if let ModelKind::Ftrl { l2, .. } = &mut self.model {
            *l2 = Some(v.0);
        }
    }

    fn ex_standardize(&self) -> Option<bool> {
        match &self.model {
            ModelKind::Ftrl { standardize, .. } => *standardize,
            _ => None,
        }
    }

    fn put_standardize(&mut self, v: bool) {
        if let ModelKind::Ftrl { standardize, .. } = &mut self.model {
            *standardize = Some(v);
        }
    }

    fn ex_schedule(&self) -> Option<String> {
        match &self.model {
            ModelKind::Sgd { schedule, .. } => schedule.clone(),
            _ => None,
        }
    }

    fn put_schedule(&mut self, v: String) {
        if let ModelKind::Sgd { schedule, .. } = &mut self.model {
            *schedule = Some(v);
        }
    }

    fn ex_learning_rate(&self) -> Option<Num> {
        match &self.model {
            ModelKind::Sgd { learning_rate, .. } => learning_rate.map(Num),
            _ => None,
        }
    }

    fn put_learning_rate(&mut self, v: Num) {
        if let ModelKind::Sgd { learning_rate, .. } = &mut self.model {
            *learning_rate = Some(v.0);
        }
    }

    fn ex_power(&self) -> Option<Num> {
        match &self.model {
            ModelKind::Sgd { power, .. } => power.map(Num),
            _ => None,
        }
    }

    fn put_power(&mut self, v: Num) {
        if let ModelKind::Sgd { power, .. } = &mut self.model {
            *power = Some(v.0);
        }
    }

    fn ex_gamma(&self) -> Option<GammaPin> {
        match &self.model {
            ModelKind::Krls(k) => {
                if let Some(g) = k.gamma {
                    Some(GammaPin::Absolute(Num(g)))
                } else {
                    k.scale_precision.map(|p| GammaPin::Auto(Num(p)))
                }
            }
            _ => None,
        }
    }

    fn put_gamma(&mut self, v: GammaPin) {
        match (&mut self.model, v) {
            (ModelKind::Krls(k), GammaPin::Absolute(g)) => k.gamma = Some(g.0),
            (ModelKind::Krls(k), GammaPin::Auto(p)) => k.scale_precision = Some(p.0),
            _ => {}
        }
    }

    fn ex_reg_covar(&self) -> Option<RegCovar> {
        match &self.model {
            ModelKind::Gmm(g) => g.reg_covar,
            _ => None,
        }
    }

    fn put_reg_covar(&mut self, v: RegCovar) {
        if let ModelKind::Gmm(g) = &mut self.model {
            g.reg_covar = Some(v);
        }
    }

    fn ex_alpha(&self) -> Option<AlphaPin> {
        match &self.model {
            ModelKind::Bandit(b) => b.alpha,
            _ => None,
        }
    }

    fn put_alpha(&mut self, v: AlphaPin) {
        if let ModelKind::Bandit(b) = &mut self.model {
            b.alpha = Some(v);
        }
    }

    fn ex_split_test(&self) -> Option<String> {
        match &self.model {
            ModelKind::HoeffdingTreeClassifier(t) => t.split_test.clone(),
            _ => None,
        }
    }

    fn ex_leaf_prediction(&self) -> Option<String> {
        match &self.model {
            ModelKind::HoeffdingTreeRegressor(t) => t.leaf_prediction.clone(),
            _ => None,
        }
    }

    fn put_leaf_prediction(&mut self, v: String) {
        if let ModelKind::HoeffdingTreeRegressor(t) = &mut self.model {
            t.leaf_prediction = Some(v);
        }
    }

    fn ex_rls_delta(&self) -> Option<Num> {
        match &self.model {
            ModelKind::Rls { delta, .. } => delta.map(Num),
            _ => self.base_spec()?.ok()?.ex_rls_delta(),
        }
    }

    fn put_rls_delta(&mut self, v: Num) {
        match &mut self.model {
            ModelKind::Rls { delta, .. } => *delta = Some(v.0),
            ModelKind::OnlineBaggingRegressor(w) => w.base.put_rls_delta(v.0),
            _ => {}
        }
    }

    fn ex_eps_outlier_threshold(&self) -> Option<Num> {
        match &self.model {
            ModelKind::Pa {
                eps_outlier_threshold,
                ..
            }
            | ModelKind::Sgd {
                eps_outlier_threshold,
                ..
            } => *eps_outlier_threshold,
            _ => self.base_spec()?.ok()?.ex_eps_outlier_threshold(),
        }
    }

    fn put_eps_outlier_threshold(&mut self, v: Num) {
        match &mut self.model {
            ModelKind::Pa {
                eps_outlier_threshold,
                ..
            }
            | ModelKind::Sgd {
                eps_outlier_threshold,
                ..
            } => *eps_outlier_threshold = Some(v),
            ModelKind::OnlineBaggingRegressor(w) => w.base.put_eps_outlier_threshold(v),
            _ => {}
        }
    }

    fn ex_start_outlier_threshold(&self) -> Option<Num> {
        match &self.model {
            ModelKind::Sgd {
                start_outlier_threshold,
                ..
            } => *start_outlier_threshold,
            _ => self.base_spec()?.ok()?.ex_start_outlier_threshold(),
        }
    }

    fn put_start_outlier_threshold(&mut self, v: Num) {
        match &mut self.model {
            ModelKind::Sgd {
                start_outlier_threshold,
                ..
            } => *start_outlier_threshold = Some(v),
            ModelKind::OnlineBaggingRegressor(w) => w.base.put_start_outlier_threshold(v),
            _ => {}
        }
    }

    fn put_split_test(&mut self, v: String) {
        if let ModelKind::HoeffdingTreeClassifier(t) = &mut self.model {
            t.split_test = Some(v);
        }
    }

    fn ex_mean_precision_prior(&self) -> Option<Num> {
        match &self.model {
            ModelKind::Bocpd {
                mean_precision_prior,
                ..
            } => mean_precision_prior.map(Num),
            _ => None,
        }
    }

    fn put_mean_precision_prior(&mut self, v: Num) {
        if let ModelKind::Bocpd {
            mean_precision_prior,
            ..
        } = &mut self.model
        {
            *mean_precision_prior = Some(v.0);
        }
    }

    fn ex_warm_outlier_threshold(&self) -> Option<Num> {
        match &self.model {
            ModelKind::Bocpd {
                warm_outlier_threshold,
                ..
            } => *warm_outlier_threshold,
            _ => None,
        }
    }

    fn put_warm_outlier_threshold(&mut self, v: Num) {
        if let ModelKind::Bocpd {
            warm_outlier_threshold,
            ..
        } = &mut self.model
        {
            *warm_outlier_threshold = Some(v);
        }
    }

    fn ex_max_break_date_error(&self) -> Option<Num> {
        match &self.model {
            ModelKind::Bocpd {
                max_break_date_error,
                ..
            } => *max_break_date_error,
            _ => None,
        }
    }

    fn put_max_break_date_error(&mut self, v: Num) {
        if let ModelKind::Bocpd {
            max_break_date_error,
            ..
        } = &mut self.model
        {
            *max_break_date_error = Some(v);
        }
    }

    fn ex_radius(&self) -> Option<RadiusPin> {
        match &self.model {
            ModelKind::HoeffdingTreeRegressor(t) => t.radius.map(|r| RadiusPin::Fixed(Num(r))),
            _ => None,
        }
    }

    fn ex_prior_level(&self) -> Option<String> {
        match &self.model {
            ModelKind::Bocpd { prior_level, .. } => prior_level.clone(),
            _ => None,
        }
    }

    fn ex_iv_floor(&self) -> Option<IvFloorPin> {
        match &self.model {
            ModelKind::Rcov { iv_floor, .. } => iv_floor.map(|f| IvFloorPin::Fixed(Num(f))),
            _ => None,
        }
    }

    fn put_radius(&mut self, v: RadiusPin) {
        if let (ModelKind::HoeffdingTreeRegressor(t), RadiusPin::Fixed(n)) = (&mut self.model, v) {
            t.radius = Some(n.0);
        }
    }

    fn put_iv_floor(&mut self, v: IvFloorPin) {
        if let (ModelKind::Rcov { iv_floor, .. }, IvFloorPin::Fixed(n)) = (&mut self.model, v) {
            *iv_floor = Some(n.0);
        }
    }

    fn put_prior_level(&mut self, v: String) {
        if let ModelKind::Bocpd { prior_level, .. } = &mut self.model {
            *prior_level = Some(v);
        }
    }

    // Each key's default in an era, `None` where it does not apply. A
    // default read off a rule of the spec's other settings shares the rule
    // between the eras; `released_defaults_are_frozen` holds the released
    // values, so a rule that moves is seen to move them.

    fn d_min_settled_frac(&self, era: Era) -> Option<Num> {
        Some(Num(era.num("min_settled_frac", 0.0)))
    }

    fn d_max_error_inflation(&self, era: Era) -> Option<Num> {
        Some(Num(match self.model {
            // `hawkes` likewise: its fit is a least-squares solve, and the
            // events it rests on, against its parameters, are the gate.
            ModelKind::EwRidge { .. }
            | ModelKind::Ar { .. }
            | ModelKind::VectorAr(_)
            | ModelKind::Hawkes { .. }
            // `tobit`'s fit carries its own estimate of the noise, as a
            // least-squares fit's does.
            | ModelKind::Tobit(_) => era.num("max_error_inflation", 2f64.sqrt()),
            // `rls` and a linear-Gaussian `kalman` read the bound on their
            // own Kish size: on now, off through 2.2.0.
            ModelKind::Rls { .. } | ModelKind::Kalman { .. } if self.takes_inflation_form() => {
                match era {
                    Era::Current => code("max_error_inflation", 2f64.sqrt()),
                    Era::Released => f64::INFINITY,
                }
            }
            _ => f64::INFINITY,
        }))
    }

    fn d_drift_kind(&self, _: Era) -> Option<String> {
        self.emit_drift.then(|| "page_hinkley".into())
    }

    /// Page-Hinkley's and CUSUM's; the other detectors take theirs in
    /// `drift_options`.
    fn clocked_drift(&self) -> bool {
        self.emit_drift && self.drift_kind_or_default().is_some_and(DriftKind::clocked)
    }

    fn d_drift_delta(&self, era: Era) -> Option<Num> {
        self.clocked_drift()
            .then(|| Num(era.num("drift_delta", 0.5)))
    }

    fn drift_cap_for(&self, era: Era) -> f64 {
        self.drift_options
            .as_ref()
            .and_then(|o| o.cap)
            .or_else(|| {
                self.pins()
                    .and_then(|p| p.drift_options.as_ref())
                    .and_then(|o| o.cap)
            })
            .map_or_else(
                || match era {
                    Era::Current => code("drift_cap", rheon_core::DEFAULT_PAGE_HINKLEY_CAP),
                    Era::Released => f64::INFINITY,
                },
                |n| n.0,
            )
    }

    fn d_drift_threshold(&self, era: Era) -> Option<Span> {
        // Required on a clock column: no number is the same evidence on
        // every clock.
        if !(self.clocked_drift() && self.clock.is_none()) {
            return None;
        }
        let far = self.drift_options.as_ref().and_then(|o| o.false_alarm_rate);
        let v = match (self.drift_kind_or_default(), era) {
            (Some(DriftKind::Cusum), Era::Released) => 5.0,
            (Some(DriftKind::Cusum), Era::Current) => {
                let delta = self.drift_delta_or_default();
                if let Some(r) = far {
                    rheon_core::cusum_threshold(r, delta)?
                } else {
                    let h = rheon_core::cusum_threshold(
                        rheon_core::DEFAULT_DRIFT_FALSE_ALARM_RATE,
                        delta,
                    )?;
                    code("cusum_threshold", h)
                }
            }
            (_, Era::Released) => 20.0,
            (_, Era::Current) => {
                let delta = self.drift_delta_or_default();
                let cap = self.drift_cap_for(era);
                if let Some(r) = far {
                    rheon_core::page_hinkley_threshold(r, delta, cap)?
                } else {
                    let h = rheon_core::page_hinkley_default_threshold(delta, cap)
                        .unwrap_or(rheon_core::DEFAULT_PAGE_HINKLEY_THRESHOLD);
                    code("drift_threshold", h)
                }
            }
        };
        Some(Span::Units(v))
    }

    /// Defaults for the detector `drift_kind` keeps, where it takes
    /// `drift_options` settings of its own.
    fn d_drift_options(&self, era: Era) -> Option<DriftOptions> {
        if !self.emit_drift {
            return None;
        }
        let adwin = rheon_core::AdwinCfg::default();
        let kswin = rheon_core::KswinCfg::default();
        let has_far = self
            .drift_options
            .as_ref()
            .is_some_and(|o| o.false_alarm_rate.is_some());
        let o = match self.drift_kind_or_default()? {
            DriftKind::PageHinkley => DriftOptions {
                cap: Some(Num(match era {
                    Era::Current => code("drift_cap", rheon_core::DEFAULT_PAGE_HINKLEY_CAP),
                    Era::Released => f64::INFINITY,
                })),
                ..DriftOptions::default()
            },
            DriftKind::Cusum => DriftOptions {
                autocorr_adjust: Some(matches!(era, Era::Current)),
                ..DriftOptions::default()
            },
            DriftKind::Adwin => DriftOptions {
                delta: (!has_far).then_some(adwin.delta),
                scan_every_rows: Some(adwin.clock),
                max_buckets: Some(adwin.max_buckets as u64),
                min_window_length: Some(adwin.min_window_length),
                grace_period: Some(adwin.grace_period),
                max_width: Some(adwin.max_width),
                range: Some(RangeOption::Named("window".into())),
                restart: Some(adwin.restart),
                ..DriftOptions::default()
            },
            DriftKind::Kswin => match era {
                Era::Released => DriftOptions {
                    alpha: (!has_far).then_some(0.005),
                    window_rows: Some(100),
                    stat_size: Some(30),
                    seed: Some(kswin.seed),
                    restart: Some(kswin.restart),
                    ..DriftOptions::default()
                },
                Era::Current => {
                    let has_mes = self
                        .drift_options
                        .as_ref()
                        .is_some_and(|o| o.min_effect_size.is_some());
                    let c = self
                        .drift_options
                        .as_ref()
                        .map_or(kswin, DriftOptions::kswin);
                    DriftOptions {
                        alpha: (!has_far).then_some(c.alpha),
                        window_rows: Some(c.window_size as u64),
                        stat_size: (!has_mes).then_some(c.stat_size as u64),
                        seed: Some(c.seed),
                        restart: Some(c.restart),
                        ..DriftOptions::default()
                    }
                }
            },
            DriftKind::Ddm => DriftOptions {
                warm_start: Some(super::drift::WARM_START),
                drift_sigmas: Some(super::drift::DDM_SIGMAS),
                ..DriftOptions::default()
            },
            DriftKind::Eddm => DriftOptions {
                warm_start: Some(super::drift::WARM_START),
                beta: Some(super::drift::EDDM_BETA),
                ..DriftOptions::default()
            },
        };
        Some(o)
    }

    fn d_conformal_rate(&self, era: Era) -> Option<ConformalRate> {
        self.conformal
            .is_some()
            .then(|| ConformalRate::Fixed(era.num("conformal_rate", ConformalRate::DEFAULT)))
    }

    fn d_conformal_p_window_rows(&self, _: Era) -> Option<usize> {
        (self.emit_conformal_p
            && self.conformal_p_window_size.is_none()
            && self.conformal_p_span_rule().is_none())
        .then(|| self.conformal_p_window_rows_rule())
    }

    fn d_conformal_p_window_span(&self, _: Era) -> Option<Num> {
        self.conformal_p_span_rule().map(Num)
    }

    fn d_resid_autocorr_lag(&self, _: Era) -> Option<usize> {
        self.emit_autocorr.then_some(1)
    }

    fn d_average_eta(&self, era: Era) -> Option<AverageEtaPin> {
        self.emit_averaged.then(|| match era {
            Era::Released => AverageEtaPin::Fixed(Num(1.0)),
            Era::Current if self.ranks_on_score() => AverageEtaPin::Auto,
            Era::Current => AverageEtaPin::Fixed(Num(era.num("average_eta", 1.0))),
        })
    }

    fn d_arch_lm_lags(&self, era: Era) -> Option<usize> {
        self.emit_arch_lm.then_some(match era {
            Era::Current => rheon_core::DEFAULT_ARCH_LM_LAGS,
            Era::Released => 10,
        })
    }

    fn d_white_interaction_terms(&self, _: Era) -> Option<bool> {
        self.emit_white.then_some(true)
    }

    fn d_ljung_box_lags(&self, _: Era) -> Option<usize> {
        self.emit_specification.then_some(10)
    }

    fn d_memory_multiples(&self, _: Era) -> Option<BTreeMap<String, u32>> {
        let m: BTreeMap<String, u32> = self
            .diagnostic_memories()
            .into_iter()
            .filter(|(_, _, on, given)| *on && given.is_none())
            .map(|(key, _, _, _)| (key.to_string(), Self::memory_multiple_rule(key)))
            .collect();
        (!m.is_empty()).then_some(m)
    }

    fn d_ridge(&self, era: Era) -> Option<RidgePin> {
        let abs = || RidgePin::Absolute(FloatOrList::Float(Num(era.num("ridge", 1e-6))));
        let rel = || RidgePin::Relative(Num(era.num("ridge", 1e-6)));
        let use_rel = |standardize: bool, sum_scale: bool| {
            matches!(era, Era::Current) && !standardize && !sum_scale
        };
        match &self.model {
            ModelKind::EwRidge {
                evidence,
                standardize,
                ridge_scale,
                ..
            } => (!evidence).then(|| {
                if use_rel(*standardize, *ridge_scale == super::RidgeScale::Sum) {
                    rel()
                } else {
                    abs()
                }
            }),
            ModelKind::Huber {
                standardize,
                ridge_scale,
                ..
            } => Some(
                if use_rel(*standardize, *ridge_scale == super::RidgeScale::Sum) {
                    rel()
                } else {
                    abs()
                },
            ),
            ModelKind::Quantile { standardize, .. } => Some(if use_rel(*standardize, false) {
                rel()
            } else {
                abs()
            }),
            ModelKind::Expectile { .. } => Some(abs()),
            _ => None,
        }
    }

    fn d_l2(&self, era: Era) -> Option<Num> {
        matches!(self.model, ModelKind::Ftrl { .. }).then(|| {
            Num(match era {
                Era::Current => code("l2", 0.0),
                Era::Released => 1.0,
            })
        })
    }

    fn d_standardize(&self, era: Era) -> Option<bool> {
        matches!(self.model, ModelKind::Ftrl { .. }).then_some(match era {
            Era::Current => true,
            Era::Released => false,
        })
    }

    /// Whether this spec carries at least one finite decay (`half_life < inf`
    /// or `lam != 1`).
    pub(crate) fn has_finite_decay(&self) -> bool {
        self.decays().is_ok_and(|ds| {
            ds.iter().any(|(_, d)| match d {
                rheon_core::Decay::Halflife(h) => h.is_finite(),
                rheon_core::Decay::Lam(l) => *l != 1.0,
            })
        })
    }

    /// Whether an `sgd` spec takes the decay-matched default rate
    /// (`inv_scaling`, `power = 1`, `learning_rate = 1`; review 2026-12-11,
    /// GLM-03): neither `schedule` nor `learning_rate` given and a finite
    /// decay.
    fn sgd_decay_default(&self, era: Era) -> bool {
        matches!(era, Era::Current)
            && matches!(
                &self.model,
                ModelKind::Sgd {
                    schedule: None,
                    learning_rate: None,
                    ..
                }
            )
            && self.has_finite_decay()
    }

    fn d_schedule(&self, era: Era) -> Option<String> {
        matches!(self.model, ModelKind::Sgd { .. }).then(|| {
            if self.sgd_decay_default(era) {
                "inv_scaling".into()
            } else {
                "constant".into()
            }
        })
    }

    fn d_learning_rate(&self, era: Era) -> Option<Num> {
        if !matches!(self.model, ModelKind::Sgd { .. }) {
            return None;
        }
        if self.sgd_schedule_or_default() == Some("optimal") {
            return None;
        }
        Some(Num(if self.sgd_decay_default(era) {
            code("sgd_decay_learning_rate", 1.0)
        } else {
            era.num("learning_rate", 0.01)
        }))
    }

    fn d_power(&self, era: Era) -> Option<Num> {
        if !matches!(self.model, ModelKind::Sgd { .. }) {
            return None;
        }
        if self.sgd_schedule_or_default() != Some("inv_scaling") {
            return None;
        }
        Some(Num(if self.sgd_decay_default(era) {
            code("sgd_decay_power", 1.0)
        } else {
            era.num("power", 0.5)
        }))
    }

    /// `1 / k` absolute in 2.1.0; automatic per-feature standardization at
    /// `scale_precision = 0.25` since schema 74 (none for `kernel = "linear"`).
    fn d_gamma(&self, era: Era) -> Option<GammaPin> {
        match &self.model {
            ModelKind::Krls(k) if k.kernel.as_deref() != Some("linear") => Some(match era {
                Era::Released => GammaPin::Absolute(Num(1.0 / self.k().max(1) as f64)),
                Era::Current => GammaPin::Auto(Num(code(
                    "scale_precision",
                    rheon_core::KRLS_DEFAULT_SCALE_PRECISION,
                ))),
            }),
            _ => None,
        }
    }

    fn d_reg_covar(&self, era: Era) -> Option<RegCovar> {
        matches!(self.model, ModelKind::Gmm(_)).then(|| match era {
            Era::Current => RegCovar::Scale,
            Era::Released => RegCovar::Absolute(Num(1e-6)),
        })
    }

    /// The UCB and Thompson policies' exploration; epsilon-greedy takes
    /// none. `linucb` defaults to `"auto"` (`sqrt(2 ln(1 + W))`) in the
    /// current era and `1.0` in 2.1.0; `lints` defaults to `1.0` in both.
    fn d_alpha(&self, era: Era) -> Option<AlphaPin> {
        match &self.model {
            ModelKind::Bandit(b) if super::is_epsilon_greedy(b) => None,
            ModelKind::Bandit(b) if b.policy.as_deref() == Some("lints") => {
                Some(AlphaPin::Fixed(Num(era.num("alpha", 1.0))))
            }
            ModelKind::Bandit(_) => Some(match era {
                Era::Current => AlphaPin::Auto,
                Era::Released => AlphaPin::Fixed(Num(1.0)),
            }),
            _ => None,
        }
    }

    /// `bandit`'s prior and width scale: `"standardized"` now, `"absolute"`
    /// in 2.1.0.
    fn d_bandit_scale(&self, era: Era) -> Option<String> {
        matches!(self.model, ModelKind::Bandit(_)).then(|| {
            match era {
                Era::Current => "standardized",
                Era::Released => "absolute",
            }
            .into()
        })
    }

    fn d_limits(&self, era: Era) -> Option<BTreeMap<String, LimitPin>> {
        let ModelKind::HalfSpaceTrees(h) = &self.model else {
            return None;
        };
        let given = h.limits.as_ref();
        let pin = match era {
            Era::Current => LimitPin::Learned,
            Era::Released => LimitPin::Fixed([0.0, 1.0]),
        };
        let l: BTreeMap<String, LimitPin> = self
            .features
            .iter()
            .filter(|f| given.is_none_or(|g| !g.contains_key(*f)))
            .map(|f| (f.clone(), pin))
            .collect();
        (!l.is_empty()).then_some(l)
    }

    /// The refit of the first rows where a spec gives no count or span:
    /// `"adaptive"` now, `"fixed"` in 2.1.0 and 2.2.0.
    fn d_refit_rule(&self, era: Era) -> Option<String> {
        let left_out = match &self.model {
            ModelKind::Huber {
                huber_refit_rows,
                huber_refit_span,
                ..
            } => huber_refit_rows.is_none() && huber_refit_span.is_none(),
            // `quantile` keeps its fixed count in every release so far.
            ModelKind::Sgd {
                loss,
                huber_refit_rows,
                huber_refit_span,
                ..
            } => {
                loss.as_deref() == Some("huber")
                    && huber_refit_rows.is_none()
                    && huber_refit_span.is_none()
            }
            _ => false,
        };
        left_out.then(|| {
            match era {
                Era::Current => "adaptive",
                Era::Released => "fixed",
            }
            .into()
        })
    }

    fn d_split_test(&self, era: Era) -> Option<String> {
        match &self.model {
            ModelKind::HoeffdingTreeClassifier(t) if t.merit_preprune != Some(false) => {
                Some(match era {
                    Era::Current => "class_means".into(),
                    Era::Released => "hoeffding".into(),
                })
            }
            _ => None,
        }
    }

    fn d_leaf_prediction(&self, era: Era) -> Option<String> {
        matches!(self.model, ModelKind::HoeffdingTreeRegressor(_)).then(|| match era {
            Era::Current => rheon_core::HoeffdingTreeRegressorCfg::default()
                .leaf_prediction
                .name()
                .into(),
            Era::Released => "mean".into(),
        })
    }

    fn d_window_lags_origin(&self, era: Era) -> Option<String> {
        let counted = era == Era::Current || self.state_cap_given().is_none();
        (!counted && self.window_origin_bytes() > 0).then(|| "uncounted".into())
    }

    /// No prior now, or one row's where the spec gives the coefficients it
    /// is centred on; one row's in 2.2.0.
    fn d_rls_delta(&self, era: Era) -> Option<Num> {
        match &self.model {
            ModelKind::Rls { coef_prior, .. } => Some(Num(match era {
                Era::Current if coef_prior.is_none() => code("rls_delta", 0.0),
                _ => 1.0,
            })),
            // A wrapper's members are built with its pins (`base_spec`).
            _ => self.base_spec()?.ok()?.d_rls_delta(era),
        }
    }

    /// 4.8 standard deviations now ([`rheon_core::EPS_OUTLIER_THRESHOLD`]),
    /// where the model draws a tube; none held before schema 78.
    fn d_eps_outlier_threshold(&self, era: Era) -> Option<Num> {
        let tube = match &self.model {
            ModelKind::Pa { .. } => true,
            ModelKind::Sgd { .. } => self.model.target_part_since_78(),
            // A wrapper's members are built with its pins (`base_spec`).
            _ => return self.base_spec()?.ok()?.d_eps_outlier_threshold(era),
        };
        tube.then(|| {
            Num(match era {
                Era::Current => code("eps_outlier_threshold", rheon_core::EPS_OUTLIER_THRESHOLD),
                Era::Released => f64::INFINITY,
            })
        })
    }

    /// 2 robust scales now ([`rheon_core::SGD_START_OUTLIER_THRESHOLD`]),
    /// where the loss's gradient is a sign and there is an intercept to start;
    /// the mean of the first rows before schema 78.
    fn d_start_outlier_threshold(&self, era: Era) -> Option<Num> {
        let ModelKind::Sgd { loss, .. } = &self.model else {
            // A wrapper's members are built with its pins (`base_spec`).
            return self.base_spec()?.ok()?.d_start_outlier_threshold(era);
        };
        let signed = matches!(loss.as_deref(), Some("quantile" | "epsilon_insensitive"));
        (signed && self.fit_intercept).then(|| {
            Num(match era {
                Era::Current => code(
                    "start_outlier_threshold",
                    rheon_core::SGD_START_OUTLIER_THRESHOLD,
                ),
                Era::Released => f64::INFINITY,
            })
        })
    }

    fn d_outlier_parts(&self, era: Era) -> Option<String> {
        let narrower = era == Era::Released
            && self.outlier_threshold.is_some()
            && self.model.target_part_since_78();
        narrower.then(|| "features".into())
    }

    fn d_mean_precision_prior(&self, era: Era) -> Option<Num> {
        matches!(self.model, ModelKind::Bocpd { .. }).then(|| {
            Num(match era {
                Era::Current => code("mean_precision_prior", 0.01),
                Era::Released => 1.0,
            })
        })
    }

    fn d_warm_outlier_threshold(&self, era: Era) -> Option<Num> {
        let by_the_rows = matches!(
            &self.model,
            ModelKind::Bocpd {
                covariance_prior: None,
                obs_var: None,
                ..
            }
        );
        by_the_rows.then(|| {
            Num(match era {
                Era::Current => code(
                    "warm_outlier_threshold",
                    crate::stream::BOCPD_WARM_OUTLIER_THRESHOLD,
                ),
                Era::Released => f64::INFINITY,
            })
        })
    }

    /// Whether a rule makes `bocpd`'s full prior: two features or more, and
    /// its covariance or its degrees of freedom left out.
    pub(crate) fn bocpd_start_applies(&self) -> bool {
        let ModelKind::Bocpd {
            covariance_type,
            covariance_prior,
            degrees_of_freedom_prior,
            ..
        } = &self.model
        else {
            return false;
        };
        covariance_type.as_deref() == Some("full")
            && self.k() > 1
            && (covariance_prior.is_none() || degrees_of_freedom_prior.is_none())
    }

    fn d_bocpd_start(&self, era: Era) -> Option<String> {
        self.bocpd_start_applies().then(|| {
            match era {
                Era::Current => "shrunk",
                Era::Released => "sample",
            }
            .into()
        })
    }

    fn d_max_break_date_error(&self, era: Era) -> Option<Num> {
        matches!(self.model, ModelKind::Bocpd { .. }).then(|| {
            Num(match era {
                Era::Current => code(
                    "max_break_date_error",
                    crate::stream::BOCPD_MAX_BREAK_DATE_ERROR,
                ),
                Era::Released => f64::INFINITY,
            })
        })
    }

    fn d_prior_level(&self, era: Era) -> Option<String> {
        match &self.model {
            ModelKind::Bocpd { mean_prior, .. } => {
                Some(if matches!(era, Era::Current) && mean_prior.is_none() {
                    "birth".into()
                } else {
                    "fixed".into()
                })
            }
            _ => None,
        }
    }

    fn d_radius(&self, era: Era) -> Option<RadiusPin> {
        matches!(self.model, ModelKind::HoeffdingTreeRegressor(_)).then(|| match era {
            Era::Released => RadiusPin::Fixed(Num(0.25)),
            Era::Current => RadiusPin::Auto,
        })
    }

    /// `rcov`'s automatic kernel bandwidth IV rule: `"pilot"` (2-step Parzen
    /// kernel pilot) in [`Era::Current`]; `1.0` (raw `iv_sparse`) in
    /// [`Era::Released`].
    fn d_iv_floor(&self, era: Era) -> Option<IvFloorPin> {
        match &self.model {
            ModelKind::Rcov {
                kind, bandwidth, ..
            } if matches!(kind.as_deref(), None | Some("kernel"))
                && bandwidth.is_none()
                && self.rcov_has_block() =>
            {
                Some(match era {
                    Era::Current => IvFloorPin::Pilot,
                    Era::Released => IvFloorPin::Fixed(Num(1.0)),
                })
            }
            _ => None,
        }
    }

    // The readers: the spec's value, else its pin, else the code's default.

    /// The settled-fraction gate, `0` (off) unless set
    /// (docs/WARMUP-AND-CONVERGENCE.md §4.1.1).
    pub fn min_settled_frac_or_default(&self) -> f64 {
        self.min_settled_frac
            .or_else(|| self.pins().and_then(|p| p.min_settled_frac))
            .or_else(|| self.d_min_settled_frac(Era::Current))
            .map_or(0.0, |v| v.0)
    }

    /// The noise gate: on `ewridge`, `sqrt(2)` unless set -- the estimation
    /// variance no larger than the noise (§2), the gate that replaced its
    /// `k + 1` floor -- and so on `ar` and `vector_ar`, whose fits are
    /// `ewridge`'s and whose only other guard on the early rows is that the
    /// fit is unique (PLAN 584, M12-5 and M13-14: a 3-row `ar` with three
    /// coefficients predicted at an rmse of 242 against a noise of 1); on
    /// every other model off, infinite, unless set: those keep their
    /// `min_weight` defaults, and no default moves (docs/PLAN.md task 116,
    /// D8).
    pub fn max_error_inflation_or_default(&self) -> f64 {
        self.max_error_inflation
            .or_else(|| self.pins().and_then(|p| p.max_error_inflation))
            .or_else(|| self.d_max_error_inflation(Era::Current))
            .map_or(f64::INFINITY, |v| v.0)
    }

    // The diagnostics' defaults, each read here and nowhere else, so the
    // stream that builds a diagnostic and `crate::defaults`, which the API
    // snapshot pins them through, read one value (review 2026-10-06, AP1,
    // DB4).

    /// The drift detector's tolerance, `0.5` of the slot's residual std
    /// unless set.
    pub fn drift_delta_or_default(&self) -> f64 {
        self.drift_delta
            .or_else(|| self.pins().and_then(|p| p.drift_delta).map(|n| n.0))
            .unwrap_or_else(|| code("drift_delta", 0.5))
    }

    /// The drift detector's threshold in `sigma` times clock units: for
    /// Page-Hinkley, derived from `(drift_delta, cap)` via the capped
    /// half-normal Wald exponent to match the default `(cap = 4.0, delta = 0.5,
    /// threshold = 8.0)` Gaussian false-alarm rate (returning `8.0` exact at
    /// the defaults), or from `drift_options.false_alarm_rate` when given; for
    /// CUSUM, derived from `false_alarm_rate` (default `1e-4`, `h ≈ 8.05` at
    /// `drift_delta = 0.5`) via Siegmund's two-sided Gaussian ARL inversion.
    pub fn drift_threshold_or_default(&self) -> f64 {
        if let Some(t) = self
            .drift_threshold
            .as_ref()
            .or_else(|| self.pins().and_then(|p| p.drift_threshold.as_ref()))
        {
            return t.value();
        }
        let far = self.drift_options.as_ref().and_then(|o| o.false_alarm_rate);
        if self.drift_kind_or_default() == Some(DriftKind::Cusum) {
            let delta = self.drift_delta_or_default();
            if let Some(r) = far
                && let Some(h) = rheon_core::cusum_threshold(r, delta)
            {
                return h;
            }
            let h = rheon_core::cusum_threshold(rheon_core::DEFAULT_DRIFT_FALSE_ALARM_RATE, delta)
                .unwrap_or(5.0);
            code("cusum_threshold", h)
        } else {
            let delta = self.drift_delta_or_default();
            let cap = self.drift_cap_or_default();
            if let Some(r) = far
                && let Some(h) = rheon_core::page_hinkley_threshold(r, delta, cap)
            {
                return h;
            }
            let h = rheon_core::page_hinkley_default_threshold(delta, cap)
                .unwrap_or(rheon_core::DEFAULT_PAGE_HINKLEY_THRESHOLD);
            code("drift_threshold", h)
        }
    }

    /// The conformal step as given, or as pinned.
    fn conformal_rate_given(&self) -> Option<ConformalRate> {
        self.conformal_rate
            .or_else(|| self.pins().and_then(|p| p.conformal_rate))
    }

    /// The conformal multiplier's step with nothing waiting, `0.05` unless
    /// set (and under `"auto"`).
    pub fn conformal_rate_or_default(&self) -> f64 {
        self.conformal_rate_given().map_or_else(
            || code("conformal_rate", ConformalRate::DEFAULT),
            |r| r.base(),
        )
    }

    /// Whether the conformal step reads the rows waiting for their labels
    /// (`conformal_rate = "auto"`). Absent is the fixed 0.05, which a spec
    /// saved before the builders wrote `"auto"` has (docs/PLAN.md task 603):
    /// with nothing waiting the two are the same to the bit.
    pub fn conformal_rate_auto(&self) -> bool {
        self.conformal_rate_given().is_some_and(|r| r.is_auto())
    }

    /// The lag of `emit_autocorr`, `1` unless set.
    pub fn resid_autocorr_lag_or_default(&self) -> usize {
        self.resid_autocorr_lag
            .or_else(|| self.pins().and_then(|p| p.resid_autocorr_lag))
            .unwrap_or(1)
    }

    /// The sharpness of `emit_averaged`'s weights when fixed, `1` unless set.
    pub fn average_eta_or_default(&self) -> f64 {
        self.average_eta_given()
            .unwrap_or_else(|| code("average_eta", 1.0))
    }

    /// The resolved ridge values and whether they are variance-relative
    /// (`ridge_factor * c_ii` per slope).
    pub(crate) fn resolved_ridge(&self) -> (Vec<f64>, bool) {
        if let Some(given) = self.ex_ridge() {
            return match given {
                RidgePin::Absolute(v) => (v.to_vec(), false),
                RidgePin::Relative(n) => (vec![n.0], true),
            };
        }
        if let Some(pin) = self.pins().and_then(|p| p.ridge.as_ref()) {
            return match pin {
                RidgePin::Absolute(v) => (v.to_vec(), false),
                RidgePin::Relative(n) => (vec![n.0], true),
            };
        }
        match self.d_ridge(Era::Current) {
            Some(RidgePin::Relative(n)) => (vec![n.0], true),
            Some(RidgePin::Absolute(v)) => (v.to_vec(), false),
            None => (vec![code("ridge", 1e-6)], false),
        }
    }

    /// The ridge of a model whose default is `1e-6`, as a grid.
    pub(crate) fn ridge_or_default(&self, given: Option<&FloatOrList>) -> Vec<f64> {
        given.map_or_else(|| self.resolved_ridge().0, FloatOrList::to_vec)
    }

    /// The first of [`Self::ridge_or_default`], for a model of one ridge.
    pub(crate) fn one_ridge_or_default(&self, given: Option<f64>) -> f64 {
        given.unwrap_or_else(|| self.resolved_ridge().0[0])
    }

    /// Whether a `bandit` spec runs the schema-74 standardized prior,
    /// reward-centred intercept, and `sigma_hat`-scaled width (`true`) or
    /// 2.1.0's legacy absolute ridge and unscaled width (`false`).
    pub(crate) fn bandit_scale_free(&self) -> bool {
        self.pins().and_then(|p| p.bandit_scale.as_deref()) != Some("absolute")
    }

    /// Resolved `(gamma, scale_precision)` for `krls`: explicit values pass
    /// through so incompatible combinations are refused by `KrlsCfg::validate`;
    /// otherwise reads the pin or the current default (`scale_precision = 0.25`)
    /// for non-linear kernels. A pinned absolute `1 / k` leaves both `None` so
    /// pre-74 states keep their exact `KrlsCfg` bytes.
    pub(crate) fn resolved_krls_gamma(&self) -> (Option<f64>, Option<f64>) {
        let ModelKind::Krls(k) = &self.model else {
            return (None, None);
        };
        if k.kernel.as_deref() == Some("linear") {
            return (k.gamma, k.scale_precision);
        }
        if k.gamma.is_some() || k.scale_precision.is_some() {
            return (k.gamma, k.scale_precision);
        }
        match self.pins().and_then(|p| p.gamma.as_ref()) {
            Some(GammaPin::Absolute(g)) => (
                Some(g.0).filter(|g| *g != 1.0 / self.k().max(1) as f64),
                None,
            ),
            Some(GammaPin::Auto(p)) => (None, Some(p.0)),
            None => (
                None,
                Some(code(
                    "scale_precision",
                    rheon_core::KRLS_DEFAULT_SCALE_PRECISION,
                )),
            ),
        }
    }

    /// A pinned model default, by its reader: `ftrl`'s `l2`, `gmm`'s
    /// `reg_covar`, and `bocpd`'s `mean_precision_prior`.
    pub(crate) fn pinned_num(&self, read: impl Fn(&Pinned) -> Option<Num>) -> Option<f64> {
        self.pins().and_then(read).map(|n| n.0)
    }

    /// `sgd`'s schedule: given, pinned, or resolved from the decay
    /// (`"inv_scaling"` when neither `schedule` nor `learning_rate` is given
    /// under a finite decay, else `"constant"`).
    pub(crate) fn sgd_schedule_or_default(&self) -> Option<&str> {
        let ModelKind::Sgd { schedule, .. } = &self.model else {
            return None;
        };
        if let Some(s) = schedule.as_deref() {
            return Some(s);
        }
        if let Some(s) = self.pins().and_then(|p| p.schedule.as_deref()) {
            return Some(s);
        }
        Some(if self.sgd_decay_default(Era::Current) {
            "inv_scaling"
        } else {
            "constant"
        })
    }

    /// `sgd`'s learning rate: given, pinned, or resolved from the decay
    /// (`1.0` under the decay-matched default, else `0.01`).
    pub(crate) fn sgd_learning_rate_or_default(&self) -> f64 {
        let given = match &self.model {
            ModelKind::Sgd { learning_rate, .. } => *learning_rate,
            _ => None,
        };
        given
            .or_else(|| self.pinned_num(|p| p.learning_rate))
            .unwrap_or_else(|| {
                if self.sgd_decay_default(Era::Current) {
                    code("sgd_decay_learning_rate", 1.0)
                } else {
                    code("learning_rate", 0.01)
                }
            })
    }

    /// `hoeffding_tree_classifier`'s null-split test: given, pinned, or
    /// `"class_means"` (2.1.0 read `"hoeffding"`).
    pub(crate) fn split_test_or_default(&self) -> &str {
        if let ModelKind::HoeffdingTreeClassifier(t) = &self.model
            && let Some(w) = t.split_test.as_deref()
        {
            return w;
        }
        self.pins()
            .and_then(|p| p.split_test.as_deref())
            .unwrap_or("class_means")
    }

    /// `hoeffding_tree_regressor`'s leaves: given, pinned, or the code's
    /// default (`"adaptive"`; 2.1.0 and 2.2.0 read `"mean"`).
    pub(crate) fn tree_leaf_prediction_or_default(&self) -> String {
        if let Some(w) = self.ex_leaf_prediction() {
            return w;
        }
        self.pins()
            .and_then(|p| p.leaf_prediction.clone())
            .unwrap_or_else(|| {
                rheon_core::HoeffdingTreeRegressorCfg::default()
                    .leaf_prediction
                    .name()
                    .into()
            })
    }

    /// `sgd`'s power: given, pinned, or resolved from the decay
    /// (`1.0` under the decay-matched default, else `0.5`).
    pub(crate) fn sgd_power_or_default(&self) -> f64 {
        let given = match &self.model {
            ModelKind::Sgd { power, .. } => *power,
            _ => None,
        };
        given
            .or_else(|| self.pinned_num(|p| p.power))
            .unwrap_or_else(|| {
                if self.sgd_decay_default(Era::Current) {
                    code("sgd_decay_power", 1.0)
                } else {
                    code("power", 0.5)
                }
            })
    }
    /// `hoeffding_tree_regressor`'s quantization observer bucket radius:
    /// `Some(r)` when given explicitly or pinned to a fixed width (2.1.0's
    /// `0.25`), or `None` for per-feature adaptive `(8 / max_slots) * sd_f`.
    pub(crate) fn tree_radius_or_default(&self) -> Option<f64> {
        let given = match &self.model {
            ModelKind::HoeffdingTreeRegressor(t) => t.radius,
            _ => None,
        };
        if given.is_some() {
            return given;
        }
        match self.pins().and_then(|p| p.radius) {
            Some(RadiusPin::Fixed(n)) => Some(n.0),
            Some(RadiusPin::Auto) | None => None,
        }
    }

    /// `rls`'s prior strength: given, pinned, or this release's default.
    pub(crate) fn rls_delta_or_default(&self) -> f64 {
        self.ex_rls_delta()
            .or_else(|| self.pins().and_then(|p| p.rls_delta))
            .or_else(|| self.d_rls_delta(Era::Current))
            .map_or(0.0, |v| v.0)
    }

    /// `pa`'s and `sgd`'s `eps_outlier_threshold`: given, pinned, or this
    /// release's default, which a loss that draws no tube does not read.
    pub(crate) fn eps_outlier_threshold_or_default(&self) -> f64 {
        self.ex_eps_outlier_threshold()
            .or_else(|| self.pins().and_then(|p| p.eps_outlier_threshold))
            .or_else(|| self.d_eps_outlier_threshold(Era::Current))
            .map_or(rheon_core::EPS_OUTLIER_THRESHOLD, |v| v.0)
    }

    /// `sgd`'s `start_outlier_threshold`: given, pinned, or this build's
    /// default, which the losses that do not read it keep.
    pub(crate) fn start_outlier_threshold_or_default(&self) -> f64 {
        self.ex_start_outlier_threshold()
            .or_else(|| self.pins().and_then(|p| p.start_outlier_threshold))
            .or_else(|| self.d_start_outlier_threshold(Era::Current))
            .map_or(rheon_core::SGD_START_OUTLIER_THRESHOLD, |v| v.0)
    }

    /// `rcov`'s optional IV positivity floor under automatic kernel bandwidth:
    /// given, pinned fixed floor, or `None` for the 2-step Parzen pilot.
    pub(crate) fn rcov_iv_floor_or_default(&self) -> Option<f64> {
        let given = match &self.model {
            ModelKind::Rcov { iv_floor, .. } => *iv_floor,
            _ => None,
        };
        if given.is_some() {
            return given;
        }
        match self.pins().and_then(|p| p.iv_floor) {
            Some(IvFloorPin::Fixed(n)) => Some(n.0),
            Some(IvFloorPin::Pilot) | None => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Specs that between them reach every key.
    const SPECS: [&str; 24] = [
        r#"{"name": "a", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "emit_drift": true, "emit_autocorr": true, "conformal": 0.9, "emit_conformal_p": true, "emit_specification": true, "emit_arch_lm": true, "emit_white": true, "emit_calibration": true, "emit_breaks": true, "horizon_rows": 3, "emit_robust_se": true}"#,
        r#"{"name": "b", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0"], "clock": "t", "gap_cap": 5.0, "half_life": 40.0, "emit_drift": true, "drift_threshold": 9.0, "drift_kind": "cusum", "emit_conformal_p": true}"#,
        r#"{"name": "c", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0"], "emit_drift": true, "drift_kind": "adwin", "drift_options": {"delta": 0.01}}"#,
        r#"{"name": "d", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0"], "emit_drift": true, "drift_kind": "kswin"}"#,
        r#"{"name": "e", "model": {"type": "ewridge", "ridge": [0.1, 1.0]}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "emit_averaged": true, "emit_drift": true, "drift_kind": "eddm"}"#,
        r#"{"name": "f", "model": {"type": "ftrl"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "emit_drift": true, "drift_kind": "cusum"}"#,
        r#"{"name": "g", "model": {"type": "krls"}, "targets": ["y"], "features": ["x0", "x1", "x2"]}"#,
        r#"{"name": "h", "model": {"type": "gmm", "n_components": 2}, "features": ["x0", "x1"], "half_life": 100.0, "emit_drift": true, "drift_kind": "ddm"}"#,
        r#"{"name": "i", "model": {"type": "bandit", "arms": ["a", "b"], "policy": "linucb"}, "targets": ["y", "arm"], "features": ["x0"], "half_life": 20.0}"#,
        r#"{"name": "j", "model": {"type": "half_space_trees", "limits": {"x0": [-1.0, 1.0]}}, "targets": ["x0"], "features": ["x0", "x1"]}"#,
        r#"{"name": "k", "model": {"type": "bocpd"}, "targets": ["x0"], "features": ["x0", "x1"]}"#,
        r#"{"name": "l", "model": {"type": "hoeffding_tree_classifier", "classes": ["a", "b"]}, "targets": ["y"], "features": ["x0"], "half_life": 50.0}"#,
        r#"{"name": "m", "model": {"type": "ew_cov", "stats": ["cov", "shrinkage"], "shrinkage": "ledoit_wolf"}, "features": ["x0", "x1"], "half_life": 50.0}"#,
        r#"{"name": "n", "model": {"type": "sgd"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0}"#,
        r#"{"name": "o", "model": {"type": "sgd", "schedule": "inv_scaling"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0}"#,
        r#"{"name": "p", "model": {"type": "dependence"}, "targets": ["y"], "features": ["x0"], "half_life": 50.0}"#,
        r#"{"name": "q", "model": {"type": "hoeffding_tree_regressor"}, "targets": ["y"], "features": ["x0", "x1"]}"#,
        r#"{"name": "r", "model": {"type": "rcov", "block_rows": 40}, "features": ["x0", "x1"], "group": "g", "group_close": "monotone"}"#,
        r#"{"name": "s", "model": {"type": "huber"}, "targets": ["y"], "features": ["x0"], "half_life": 40.0}"#,
        r#"{"name": "t", "model": {"type": "marginal", "lags": [1], "window_size": 50.0, "window_lags": true}, "targets": ["y"], "features": ["x0"], "clock": "t", "gap_cap": 5.0, "half_life": "inf", "max_state_bytes": 4096}"#,
        r#"{"name": "u", "model": {"type": "bocpd", "covariance_type": "full"}, "targets": ["x0"], "features": ["x0", "x1"]}"#,
        r#"{"name": "v", "model": {"type": "pa"}, "targets": ["y"], "features": ["x0"], "half_life": 40.0}"#,
        r#"{"name": "w", "model": {"type": "sgd", "loss": "epsilon_insensitive", "learning_rate": 0.02, "schedule": "constant"}, "targets": ["y"], "features": ["x0"], "half_life": 40.0, "outlier_threshold": 5.0}"#,
        r#"{"name": "x", "model": {"type": "sgd", "loss": "quantile", "quantile": 0.9, "learning_rate": 0.02, "schedule": "constant"}, "targets": ["y"], "features": ["x0"], "half_life": 40.0}"#,
    ];

    /// The values a state saved before schema 74 is given at its load are
    /// 2.1.0's, frozen: a default whose rule a later change moves must keep
    /// its old rule for [`Era::Released`]. `rls`'s `error_inflation_form`
    /// joined them at schema 76 (PLAN 763): 2.1.0 read the in-sample form
    /// there too, which no key said while the model took none.
    #[test]
    fn released_defaults_are_frozen() {
        let mut seen = std::collections::BTreeSet::new();
        let got: Vec<String> = SPECS
            .iter()
            .map(|text| {
                let mut s: Spec = serde_json::from_str(text).unwrap();
                s.pin(Era::Released);
                let v = serde_json::to_value(s.pins().cloned().unwrap_or_default()).unwrap();
                seen.extend(v.as_object().unwrap().keys().cloned());
                format!("{}: {v}", s.name)
            })
            .collect();
        if std::env::var_os("PRINT_RELEASED_DEFAULTS").is_some() {
            println!("{}", got.join("\n"));
        }
        assert_eq!(got.join("\n"), RELEASED.trim());
        let all: std::collections::BTreeSet<String> =
            PINNED_KEYS.iter().map(ToString::to_string).collect();
        assert_eq!(seen, all, "a key no spec here reaches");
        // And today's code resolves the same, but for the defaults that have
        // moved since, each of which does move.
        let mut moved: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for text in SPECS {
            let mut a: Spec = serde_json::from_str(text).unwrap();
            let mut b = a.clone();
            a.pin(Era::Released);
            b.pin(Era::Current);
            let mut a = serde_json::to_value(a.pinned).unwrap();
            let mut b = serde_json::to_value(b.pinned).unwrap();
            for key in MOVED {
                if a.get(key) != b.get(key) {
                    moved.insert(key);
                }
                for v in [&mut a, &mut b] {
                    if let Some(o) = v.as_object_mut() {
                        o.remove(key);
                    }
                }
            }
            assert_eq!(a, b, "{text}");
        }
        assert_eq!(moved.into_iter().collect::<Vec<_>>(), MOVED);
    }

    /// The defaults that have moved since 2.1.0:
    /// - `alpha`: `linucb` from fixed `1.0` to `"auto"` (`sqrt(2 ln(1 + W))`) (review 1211, TREE-02);
    /// - `average_eta`: from `1.0` to `"auto"` (`R / 2`) on score-ranked grids (review 1211, STR-02);
    /// - `bandit_scale`: from `"absolute"` (absolute ridge, zero reward centre, unscaled width) to `"standardized"` (standardized context prior, pooled reward-mean centring, `sigma_hat`-scaled width) (review 1211, CEN-01/TREE-02);
    /// - `drift_options`: Page-Hinkley `cap` from `"inf"` to `4.0` (REG-02), KSWIN `alpha` from `0.005` to `1e-4` (REG-03);
    /// - `drift_threshold`: Page-Hinkley from `20.0` to `8.0` (REG-02), CUSUM from `5.0` to Siegmund `1e-4` (~`8.05`, REG-03);
    /// - `error_inflation_form`: from `"in_sample"` to `"bound"` (review 1211, EWR-01);
    /// - `gamma`: from absolute `1 / k` to per-feature standardized `{"scale_precision": 0.25}` on non-linear `krls` (review 1211, CEN-02);
    /// - `hac_kernel`: from Bartlett's window to the truncated one under a declared horizon (review 1211, HSP-04);
    /// - `iv_floor`: from raw `iv_sparse` (`1.0`) to two-scale de-biasing with floor `0.05` on automatic-bandwidth `rcov` (review 1211, VOL-01);
    /// - `l2` and `standardize`: `ftrl` defaults `0.0` and `true` (review 1211, GLM-01);
    /// - `learning_rate`, `power`, `schedule`: `sgd` decay-matched default under finite decay (review 1211, GLM-03);
    /// - `limits`: `half_space_trees` learns omitted feature bounds from the first window (`"learned"`) instead of `[0.0, 1.0]` (review 1211, TREE-08/RUN-09);
    /// - `mean_precision_prior` and `prior_level`: `bocpd` birth-level prior with `kappa_0 = 0.01` (review 1211, REG-01);
    /// - `measures`: `dependence` default from `["mi"]` to `["mi_mm"]` (review 1211, COV-02);
    /// - `radius`: `hoeffding_tree_regressor` adaptive `(8 / max_slots) * sd_f` default (`"auto"` vs 2.1.0's `0.25`; review 1211, TREE-03);
    /// - `reg_covar`: `gmm` per-feature variance-relative floor `"scale"` (review 1211, REG-05);
    /// - `ridge`: from absolute `1e-6` to variance-relative `{"relative": 1e-6}` on unstandardized mean-scale `ewridge`, `huber`, and `quantile` (review 1211, EWR-02/GLM-02);
    /// - `selection_half_life`: from `"own"` to the grid's geometric-mean half-life (review 1211, STR-01);
    /// - `shrinkage_target`: `ew_cov` and `ew_class` default from `"identity"` to `"diagonal"` (review 1211, COV-01);
    /// - `split_test`: from `"hoeffding"` to `"class_means"` on `hoeffding_tree_classifier` (review 1211, TREE-04).
    /// - `refit_rule`: `huber` and `sgd(loss="huber")` refit their first rows adaptively, not at a fixed count (PLAN 751).
    /// - `max_error_inflation`: `rls` and linear-Gaussian `kalman` from `inf` to `√2`, on the bound (PLAN 763).
    /// - `leaf_prediction`: `hoeffding_tree_regressor` from `"mean"` to `"adaptive"` (the user, 2026-12-19).
    /// - `window_lags_origin`: `marginal`'s cap counts the origin of its windowed lags, and a new spec holds no key (PLAN 1062).
    /// - `rls_delta`: from a prior of one row to none (PLAN 906).
    /// - `max_break_date_error`: `bocpd` from `inf`, runs dropped by `prune_below` alone, to 0.5 (PLAN 987).
    /// - `warm_outlier_threshold`: `bocpd`'s prior from every one of the first rows' values to those within 4 standard deviations of the rest.
    /// - `bocpd_start`: `bocpd`'s full prior from the sample covariance counted as a row to a shrunk one counted as `(d + 1)/2`.
    /// - `eps_outlier_threshold`: `pa` and `sgd(loss="epsilon_insensitive")` hold a far target in their tube's spread, from holding none (PLAN 985).
    /// - `outlier_parts`: `outlier_threshold` judges the targets of `sgd(loss="epsilon_insensitive")` too, and a new spec holds no key (PLAN 985).
    /// - `start_outlier_threshold`: `sgd(loss="quantile")` and `sgd(loss="epsilon_insensitive")` start at a robust centre of their first rows, from their mean (PLAN 985).
    const MOVED: [&str; 35] = [
        "alpha",
        "average_eta",
        "bandit_scale",
        "bocpd_start",
        "drift_options",
        "drift_threshold",
        "eps_outlier_threshold",
        "error_inflation_form",
        "gamma",
        "hac_kernel",
        "iv_floor",
        "l2",
        "leaf_prediction",
        "learning_rate",
        "limits",
        "max_break_date_error",
        "max_error_inflation",
        "mean_precision_prior",
        "measures",
        "outlier_parts",
        "power",
        "prior_level",
        "radius",
        "refit_rule",
        "reg_covar",
        "ridge",
        "rls_delta",
        "schedule",
        "selection_half_life",
        "shrinkage_target",
        "split_test",
        "standardize",
        "start_outlier_threshold",
        "warm_outlier_threshold",
        "window_lags_origin",
    ];

    const RELEASED: &str = r#"
a: {"arch_lm_lags":10,"conformal_p_window_rows":400,"conformal_rate":0.05,"drift_delta":0.5,"drift_kind":"page_hinkley","drift_options":{"cap":"inf"},"drift_threshold":20.0,"error_inflation_form":"in_sample","hac_kernel":"bartlett","ljung_box_lags":10,"max_error_inflation":1.4142135623730951,"memory_multiples":{"breaks_half_life":1,"calibration_half_life":4,"robust_se_half_life":1,"specification_half_life":1},"min_settled_frac":0.0,"resid_autocorr_lag":1,"ridge":1e-6,"white_interaction_terms":true}
b: {"conformal_p_window_span":400.0,"drift_delta":0.5,"drift_options":{"autocorr_adjust":false},"error_inflation_form":"in_sample","max_error_inflation":"inf","min_settled_frac":0.0,"rls_delta":1.0}
c: {"drift_options":{"grace_period":10,"max_buckets":5,"max_width":1000000,"min_window_length":5,"range":"window","restart":true,"scan_every_rows":32},"error_inflation_form":"in_sample","max_error_inflation":"inf","min_settled_frac":0.0,"rls_delta":1.0}
d: {"drift_options":{"alpha":0.005,"restart":true,"seed":0,"stat_size":30,"window_rows":100},"error_inflation_form":"in_sample","max_error_inflation":"inf","min_settled_frac":0.0,"rls_delta":1.0}
e: {"average_eta":1.0,"drift_options":{"beta":0.9,"warm_start":30},"error_inflation_form":"in_sample","max_error_inflation":1.4142135623730951,"min_settled_frac":0.0,"selection_half_life":"own"}
f: {"drift_delta":0.5,"drift_options":{"autocorr_adjust":false},"drift_threshold":5.0,"l2":1.0,"max_error_inflation":"inf","min_settled_frac":0.0,"standardize":false}
g: {"gamma":0.3333333333333333,"max_error_inflation":"inf","min_settled_frac":0.0}
h: {"drift_options":{"drift_sigmas":3.0,"warm_start":30},"max_error_inflation":"inf","min_settled_frac":0.0,"reg_covar":1e-6}
i: {"alpha":1.0,"bandit_scale":"absolute","max_error_inflation":"inf","min_settled_frac":0.0}
j: {"limits":{"x1":[0.0,1.0]},"max_error_inflation":"inf","min_settled_frac":0.0}
k: {"max_break_date_error":"inf","max_error_inflation":"inf","mean_precision_prior":1.0,"min_settled_frac":0.0,"prior_level":"fixed","warm_outlier_threshold":"inf"}
l: {"max_error_inflation":"inf","min_settled_frac":0.0,"split_test":"hoeffding"}
m: {"max_error_inflation":"inf","min_settled_frac":0.0,"shrinkage_target":"identity"}
n: {"learning_rate":0.01,"max_error_inflation":"inf","min_settled_frac":0.0,"schedule":"constant"}
o: {"learning_rate":0.01,"max_error_inflation":"inf","min_settled_frac":0.0,"power":0.5}
p: {"max_error_inflation":"inf","measures":["mi"],"min_settled_frac":0.0}
q: {"leaf_prediction":"mean","max_error_inflation":"inf","min_settled_frac":0.0,"radius":0.25}
r: {"iv_floor":1.0,"max_error_inflation":"inf","min_settled_frac":0.0}
s: {"max_error_inflation":"inf","min_settled_frac":0.0,"refit_rule":"fixed","ridge":1e-6}
t: {"max_error_inflation":"inf","min_settled_frac":0.0,"window_lags_origin":"uncounted"}
u: {"bocpd_start":"sample","max_break_date_error":"inf","max_error_inflation":"inf","mean_precision_prior":1.0,"min_settled_frac":0.0,"prior_level":"fixed","warm_outlier_threshold":"inf"}
v: {"eps_outlier_threshold":"inf","max_error_inflation":"inf","min_settled_frac":0.0}
w: {"eps_outlier_threshold":"inf","max_error_inflation":"inf","min_settled_frac":0.0,"outlier_parts":"features","start_outlier_threshold":"inf"}
x: {"max_error_inflation":"inf","min_settled_frac":0.0,"start_outlier_threshold":"inf"}
"#;

    /// A state of schema 74 (a build before 2.2.0) holds every pin but `refit_rule`, and is
    /// given 2.1.0's fixed count at its load; one of 75 holds its own; a
    /// count given takes no pin.
    #[test]
    fn a_schema_74_spec_keeps_the_fixed_refit() {
        let text = SPECS[18];
        let mut s: Spec = serde_json::from_str(text).unwrap();
        s.pin(Era::Current);
        let mut old = s.clone();
        old.pinned.as_mut().unwrap().refit_rule = None;
        let mut specs = [old.clone()];
        pin_released(&mut specs, PINNED_FROM_SCHEMA);
        assert!(specs[0].refit_fixed());
        let mut specs = [old];
        pin_released(&mut specs, REFIT_PINNED_FROM_SCHEMA);
        assert!(!specs[0].refit_fixed());
        assert_eq!(
            s.pins().unwrap().refit_rule.as_deref(),
            Some("adaptive"),
            "a new spec takes the adaptive rule"
        );
        let mut given: Spec = serde_json::from_str(
            &text.replace(r#""huber"}"#, r#""huber", "huber_refit_rows": 500}"#),
        )
        .unwrap();
        given.pin(Era::Released);
        assert!(given.pins().is_none_or(|p| p.refit_rule.is_none()));
    }

    /// `bocpd_start` is the rule for a covariance between features: a full
    /// model of two features or more that leaves out its `covariance_prior`
    /// or its `degrees_of_freedom_prior` holds it, and one of a single
    /// feature, which has no covariance to shrink, does not.
    #[test]
    fn only_a_full_bocpd_of_two_features_or_more_holds_its_start() {
        let held = |kind: &str, features: &str, given: &str| {
            let mut s: Spec = serde_json::from_str(&format!(
                r#"{{"name": "b", "model": {{"type": "bocpd", "covariance_type": "{kind}"{given}}},
                    "features": [{features}]}}"#
            ))
            .unwrap();
            s.pin(Era::Current);
            s.pins().and_then(|p| p.bocpd_start.clone())
        };
        let two = r#""x0", "x1""#;
        let cov = r#", "covariance_prior": [1.0, 0.0, 0.0, 1.0]"#;
        let dof = r#", "degrees_of_freedom_prior": 4.0"#;
        for given in ["", cov, dof] {
            assert_eq!(held("full", two, given).as_deref(), Some("shrunk"));
        }
        assert_eq!(held("full", two, &format!("{cov}{dof}")), None);
        assert_eq!(held("diag", two, ""), None);
        assert_eq!(held("full", r#""x0""#, ""), None);
    }

    /// A state of 75, 2.2.0's, goes on without the origin counted; one of 76
    /// is as it was written; and a `marginal` with no window, no lags or no
    /// cap takes no pin.
    #[test]
    fn a_schema_75_window_goes_on_with_its_origin_uncounted() {
        let new: Spec = serde_json::from_str(SPECS[19]).unwrap();
        let loaded = |s: &Spec, schema: u32| {
            let mut specs = [s.clone()];
            pin_released(&mut specs, schema);
            specs[0].window_origin_uncounted()
        };
        for schema in [72, 74, 75] {
            assert!(loaded(&new, schema), "{schema}");
        }
        assert!(!loaded(&new, 76));
        let plain = SPECS[19].replace(r#", "window_size": 50.0, "window_lags": true"#, "");
        assert!(!loaded(&serde_json::from_str(&plain).unwrap(), 75));
        let none = SPECS[19]
            .replace(r#""lags": [1], "#, "")
            .replace(r#", "window_lags": true"#, "");
        assert!(!loaded(&serde_json::from_str(&none).unwrap(), 75));
        let free = SPECS[19].replace(r#", "max_state_bytes": 4096"#, "");
        assert!(!loaded(&serde_json::from_str(&free).unwrap(), 75));
    }

    /// A state of 2.2.0 (schema 75) holds every pin but `rls_delta`, and is
    /// given its prior of one row; one of 76 holds its own; a spec that gives
    /// `delta` is pinned to none, and one that gives `coef_prior` keeps the
    /// one row its prior counts for.
    #[test]
    fn a_schema_75_rls_keeps_its_prior() {
        let text = SPECS[1];
        let mut s: Spec = serde_json::from_str(text).unwrap();
        assert_eq!(s.rls_delta_or_default(), 0.0, "unpinned");
        s.pin(Era::Current);
        assert_eq!(s.rls_delta_or_default(), 0.0, "a new bank");
        let mut old = s.clone();
        old.pinned.as_mut().unwrap().rls_delta = None;
        for (schema, want) in [(75, 1.0), (RLS_DELTA_PINNED_FROM_SCHEMA, 0.0)] {
            let mut specs = [old.clone()];
            pin_released(&mut specs, schema);
            assert_eq!(specs[0].rls_delta_or_default(), want, "schema {schema}");
        }
        let with = |given: &str| {
            let mut s: Spec =
                serde_json::from_str(&text.replace(r#""rls"}"#, &format!(r#""rls", {given}}}"#)))
                    .unwrap();
            s.pin(Era::Current);
            let pinned = s.pins().and_then(|p| p.rls_delta);
            (s.rls_delta_or_default(), pinned)
        };
        assert_eq!(with(r#""delta": 0.25"#), (0.25, None));
        assert_eq!(with(r#""delta": 0.0"#), (0.0, None));
        let (delta, pinned) = with(r#""coef_prior": [[0.0, 2.0]]"#);
        assert_eq!((delta, pinned), (1.0, Some(Num(1.0))));
        // Direct `ModelKind::Rls` pins spell back into `ModelKind::Rls::delta`
        // under `canonical`, matching an explicit `delta` in the spec.
        for (era, want) in [(Era::Current, 0.0), (Era::Released, 1.0)] {
            let mut pinned_spec: Spec = serde_json::from_str(text).unwrap();
            pinned_spec.pin(era);
            let given: Spec = serde_json::from_str(
                &text.replace(r#""rls"}"#, &format!(r#""rls", "delta": {want:?}}}"#)),
            )
            .unwrap();
            assert_eq!(canonical(pinned_spec).model, canonical(given).model);
        }
    }

    /// A `bocpd` of 2.4.0 goes on with a prior of its first rows' own sample
    /// moments, where they set it; one of schema 78 holds its own pins; and
    /// neither pin is taken where it says nothing.
    #[test]
    fn a_schema_77_bocpd_keeps_its_prior() {
        let spec = |extra: &str| -> Spec {
            serde_json::from_str(&format!(
                r#"{{"name": "k", "model": {{"type": "bocpd"{extra}}}, "features": ["a", "b"]}}"#
            ))
            .unwrap()
        };
        let pins = |s: &Spec| {
            let p = s.pins().unwrap();
            (p.warm_outlier_threshold.map(|n| n.0), p.bocpd_start.clone())
        };
        let (full, prior, nu) = (
            r#", "covariance_type": "full""#,
            r#", "covariance_prior": [1.0]"#,
            r#", "degrees_of_freedom_prior": 4.0"#,
        );
        for (extra, far, start) in [
            (String::new(), true, false),
            (full.to_owned(), true, true),
            (format!("{full}{nu}"), true, true),
            (format!("{full}{prior}"), false, true),
            (format!("{full}{prior}{nu}"), false, false),
            (r#", "obs_var": 1.0"#.to_owned(), false, false),
        ] {
            let was = |on: bool, v: f64| on.then_some(v);
            let rule = |on: bool, v: &str| on.then(|| v.to_owned());
            let mut new = spec(&extra);
            new.pin(Era::Current);
            assert_eq!(
                pins(&new),
                (was(far, 4.0), rule(start, "shrunk")),
                "{extra}"
            );
            let mut old = new.clone();
            let p = old.pinned.as_mut().unwrap();
            (p.warm_outlier_threshold, p.bocpd_start) = (None, None);
            let mut specs = [old.clone(), new.clone()];
            pin_released(&mut specs, BREAK_DATE_PINNED_FROM_SCHEMA - 1);
            assert_eq!(
                pins(&specs[0]),
                (was(far, f64::INFINITY), rule(start, "sample")),
                "{extra}"
            );
            assert_eq!(pins(&specs[1]), pins(&new), "a pin held stands: {extra}");
            let core = |s: &Spec| {
                let c = crate::stream::bocpd_cfg(s).unwrap();
                (c.warm_outlier_threshold(), c.start().is_sample())
            };
            assert_eq!(core(&specs[0]), (None, true), "{extra}");
            assert_eq!(core(&new), (was(far, 4.0), !start), "{extra}");
            let mut specs = [old];
            pin_released(&mut specs, BREAK_DATE_PINNED_FROM_SCHEMA);
            assert_eq!(pins(&specs[0]), (None, None), "{extra}");
        }
        let mut given = spec(r#", "warm_outlier_threshold": 3.0"#);
        given.pin(Era::Released);
        assert_eq!(pins(&given), (None, None));
    }

    /// A state of 2.4.0 (schema 77) holds every pin but `max_break_date_error`
    /// and is given `inf`, `prune_below` alone, which its model's
    /// configuration then says nothing of; one of 78 holds its own; and a
    /// spec that gives it is pinned to none.
    #[test]
    fn a_schema_77_bocpd_goes_on_pruning_by_mass_alone() {
        let text = SPECS[10];
        let mut s: Spec = serde_json::from_str(text).unwrap();
        let tol = |s: &Spec| crate::stream::bocpd_cfg(s).unwrap().max_break_date_error();
        assert_eq!(tol(&s), Some(0.5), "unpinned");
        s.pin(Era::Current);
        assert_eq!(tol(&s), Some(0.5), "a new bank");
        let mut old = s.clone();
        old.pinned.as_mut().unwrap().max_break_date_error = None;
        for (schema, want) in [
            (74, None),
            (77, None),
            (BREAK_DATE_PINNED_FROM_SCHEMA, Some(0.5)),
        ] {
            let mut specs = [old.clone()];
            pin_released(&mut specs, schema);
            assert_eq!(tol(&specs[0]), want, "schema {schema}");
        }
        for (given, want) in [("0.25", Some(0.25)), ("0", Some(0.0)), (r#""inf""#, None)] {
            let mut given: Spec = serde_json::from_str(&text.replace(
                r#""bocpd""#,
                &format!(r#""bocpd", "max_break_date_error": {given}"#),
            ))
            .unwrap();
            given.pin(Era::Released);
            assert_eq!(tol(&given), want);
            assert!(given.pins().unwrap().max_break_date_error.is_none());
        }
        let null = text.replace(r#""bocpd""#, r#""bocpd", "max_break_date_error": null"#);
        let err = serde_json::from_str::<Spec>(&null).unwrap_err().to_string();
        assert!(
            err.contains("invalid type: null, expected a number"),
            "{err}"
        );
    }

    /// A bagging wrapper pins its `rls` base's `delta`, and its members are
    /// built with the pin; a base that gives `delta`, or that is another
    /// kind, is pinned to none.
    #[test]
    fn a_wrapper_pins_its_bases_prior() {
        let wrapper = |base: &str| -> Spec {
            serde_json::from_str(&format!(
                r#"{{"name": "bag", "model": {{"type": "online_bagging_regressor",
                "base": {base}}}, "targets": ["y"], "features": ["x"], "half_life": 9.0}}"#
            ))
            .unwrap()
        };
        let pin = |s: &Spec| s.pins().and_then(|p| p.rls_delta);
        for (era, want) in [(Era::Current, 0.0), (Era::Released, 1.0)] {
            let mut s = wrapper(r#"{"type": "rls"}"#);
            s.pin(era);
            assert_eq!(pin(&s), Some(Num(want)));
            let base = s.base_spec().unwrap().unwrap();
            assert_eq!(base.rls_delta_or_default(), want);
            // Compared at a load, the pin is the setting it stands for.
            let given = wrapper(&format!(r#"{{"type": "rls", "delta": {want:?}}}"#));
            assert_eq!(canonical(s).model, canonical(given).model);
        }
        for base in [r#"{"type": "rls", "delta": 0.5}"#, r#"{"type": "ewridge"}"#] {
            let mut s = wrapper(base);
            s.pin(Era::Released);
            assert_eq!(pin(&s), None, "{base}");
        }
    }

    /// A state of 2.4.0 (schema 77) holds neither pin of a tube, and is given
    /// both at its load: no far target held, and the features alone judged
    /// under `outlier_threshold`. One of 78 holds its own. A spec that gives
    /// the threshold is pinned to none, and still judges what it did; and a
    /// loss that draws no tube is pinned to neither.
    #[test]
    fn a_schema_77_tube_holds_no_far_target() {
        let usual = rheon_core::EPS_OUTLIER_THRESHOLD;
        let pins = |s: &Spec| {
            let p = s.pins().cloned().unwrap_or_default();
            (p.eps_outlier_threshold.map(|t| t.0), p.outlier_parts)
        };
        let judged = |s: &Spec| s.outlier_rule().map(|r| (r.features, r.target));
        let features = || Some("features".to_owned());
        for (text, parts, before, now) in [
            (SPECS[21], None, None, None),
            (
                SPECS[22],
                features(),
                Some((true, false)),
                Some((true, true)),
            ),
        ] {
            let mut s: Spec = serde_json::from_str(text).unwrap();
            assert_eq!(s.eps_outlier_threshold_or_default(), usual, "unpinned");
            s.pin(Era::Current);
            assert_eq!(pins(&s), (Some(usual), None), "a new bank");
            assert_eq!(judged(&s), now);
            let mut old = s.clone();
            old.pinned.as_mut().unwrap().eps_outlier_threshold = None;
            for schema in [67, 72, 75, 76, 77] {
                let mut specs = [old.clone()];
                pin_released(&mut specs, schema);
                let want = (Some(f64::INFINITY), parts.clone());
                assert_eq!(pins(&specs[0]), want, "schema {schema}");
                let held = specs[0].eps_outlier_threshold_or_default();
                assert_eq!(held, f64::INFINITY, "schema {schema}");
                assert_eq!(judged(&specs[0]), before, "schema {schema}");
                // The caller's own spec goes on so, whether it leaves the
                // threshold out or gives the file's.
                let mut given: Spec = serde_json::from_str(text).unwrap();
                for _ in 0..2 {
                    let run = given.aligned(&specs[0]);
                    assert_eq!(run.eps_outlier_threshold_or_default(), f64::INFINITY);
                    assert_eq!(judged(&run), before, "schema {schema}");
                    assert_eq!(canonical(run).model, canonical(specs[0].clone()).model);
                    given.put_eps_outlier_threshold(Num(f64::INFINITY));
                }
                // Another is not the file's.
                given.put_eps_outlier_threshold(Num(usual));
                let run = given.aligned(&specs[0]);
                assert!(canonical(run).model != canonical(specs[0].clone()).model);
            }
            let mut specs = [s.clone()];
            pin_released(&mut specs, TUBE_PINNED_FROM_SCHEMA);
            assert_eq!(pins(&specs[0]), (Some(usual), None));
            // A new bank told `inf` holds none, and judges what it says.
            let mut given: Spec = serde_json::from_str(text).unwrap();
            given.put_eps_outlier_threshold(Num(f64::INFINITY));
            given.pin(Era::Current);
            assert_eq!(pins(&given), (None, None));
            assert_eq!(judged(&given), now);
        }
        for loss in ["squared", "huber", "quantile"] {
            let text = SPECS[22].replace("epsilon_insensitive", loss);
            let mut s: Spec = serde_json::from_str(&text).unwrap();
            s.pin(Era::Released);
            assert_eq!(pins(&s), (None, None), "{loss}");
        }
    }

    /// A state of 2.4.0 holds no pin of the start either, and is given the
    /// mean's at its load, for the groups it has not met; one of 78 holds its
    /// own; a spec that gives the cut is pinned to none. No other loss has the
    /// pin, nor a spec without an intercept. A wrapper pins its base's.
    #[test]
    fn a_schema_77_start_is_the_mean() {
        let usual = rheon_core::SGD_START_OUTLIER_THRESHOLD;
        let pin = |s: &Spec| {
            s.pins()
                .and_then(|p| p.start_outlier_threshold)
                .map(|t| t.0)
        };
        for text in [SPECS[22], SPECS[23]] {
            let mut s: Spec = serde_json::from_str(text).unwrap();
            assert_eq!(s.start_outlier_threshold_or_default(), usual, "unpinned");
            s.pin(Era::Current);
            assert_eq!(pin(&s), Some(usual), "a new bank");
            let mut old = s.clone();
            old.pinned.as_mut().unwrap().start_outlier_threshold = None;
            for schema in [67, 72, 75, 76, 77] {
                let mut specs = [old.clone()];
                pin_released(&mut specs, schema);
                assert_eq!(pin(&specs[0]), Some(f64::INFINITY), "schema {schema}");
                let mut given: Spec = serde_json::from_str(text).unwrap();
                for _ in 0..2 {
                    let run = given.aligned(&specs[0]);
                    assert_eq!(run.start_outlier_threshold_or_default(), f64::INFINITY);
                    assert_eq!(canonical(run).model, canonical(specs[0].clone()).model);
                    given.put_start_outlier_threshold(Num(f64::INFINITY));
                }
                // Another is not the file's.
                given.put_start_outlier_threshold(Num(usual));
                let run = given.aligned(&specs[0]);
                assert!(canonical(run).model != canonical(specs[0].clone()).model);
            }
            let mut specs = [s.clone()];
            pin_released(&mut specs, TUBE_PINNED_FROM_SCHEMA);
            assert_eq!(pin(&specs[0]), Some(usual));
            let mut given: Spec = serde_json::from_str(text).unwrap();
            given.put_start_outlier_threshold(Num(4.0));
            given.pin(Era::Released);
            assert_eq!(pin(&given), None);
            assert_eq!(given.start_outlier_threshold_or_default(), 4.0);
            let mut flat: Spec = serde_json::from_str(text).unwrap();
            flat.fit_intercept = false;
            flat.pin(Era::Released);
            assert_eq!(pin(&flat), None, "no intercept");
        }
        for loss in ["squared", "huber"] {
            let text = SPECS[22].replace("epsilon_insensitive", loss);
            let mut s: Spec = serde_json::from_str(&text).unwrap();
            s.pin(Era::Released);
            assert_eq!(pin(&s), None, "{loss}");
        }
        let wrapper = |more: &str| -> Spec {
            serde_json::from_str(&format!(
                r#"{{"name": "bag", "model": {{"type": "online_bagging_regressor", "base":
                {{"type": "sgd", "loss": "quantile", "quantile": 0.9, "learning_rate": 0.02{more}}}}},
                "targets": ["y"], "features": ["x"], "half_life": 9.0}}"#
            ))
            .unwrap()
        };
        let mut s = wrapper("");
        s.pin(Era::Released);
        assert_eq!(pin(&s), Some(f64::INFINITY));
        let base = s.base_spec().unwrap().unwrap();
        assert_eq!(base.start_outlier_threshold_or_default(), f64::INFINITY);
        let notes = s.moved_defaults();
        assert!(
            notes
                .iter()
                .any(|n| n.contains("start_outlier_threshold goes on at \"inf\"")
                    && n.ends_with("To get it, fit a new bank.")),
            "{notes:#?}"
        );
        let given = wrapper(r#", "start_outlier_threshold": "inf""#);
        assert_eq!(canonical(s).model, canonical(given).model);
    }

    /// A bagging wrapper pins the threshold of its base, `pa` or `sgd` under
    /// `"epsilon_insensitive"`, and its members are built with the pin, those
    /// of a group first met after the load too. A base that gives the
    /// threshold, or draws no tube, is pinned to none.
    #[test]
    fn a_wrapper_pins_its_bases_threshold() {
        let wrapper = |base: &str| -> Spec {
            serde_json::from_str(&format!(
                r#"{{"name": "bag", "model": {{"type": "online_bagging_regressor",
                "base": {{{base}}}}}, "targets": ["y"], "features": ["x"], "half_life": 9.0}}"#
            ))
            .unwrap()
        };
        let pin = |s: &Spec| s.pins().and_then(|p| p.eps_outlier_threshold);
        let usual = rheon_core::EPS_OUTLIER_THRESHOLD;
        for base in [
            r#""type": "pa""#,
            r#""type": "sgd", "loss": "epsilon_insensitive", "learning_rate": 0.02"#,
        ] {
            for (era, want, written) in [
                (Era::Current, usual, format!("{usual:?}")),
                (Era::Released, f64::INFINITY, r#""inf""#.to_owned()),
            ] {
                let mut s = wrapper(base);
                s.pin(era);
                assert_eq!(pin(&s), Some(Num(want)), "{base}");
                let of = s.base_spec().unwrap().unwrap();
                assert_eq!(of.eps_outlier_threshold_or_default(), want, "{base}");
                // Compared at a load, the pin is the setting it stands for.
                let mut given = wrapper(&format!(r#"{base}, "eps_outlier_threshold": {written}"#));
                // `sgd`'s other pin, of its start.
                given.pin(era);
                assert_eq!(canonical(s).model, canonical(given).model, "{base}");
            }
            let mut s = wrapper(base);
            s.pin(Era::Released);
            let notes = s.moved_defaults();
            assert!(
                notes
                    .iter()
                    .any(|n| n.contains("eps_outlier_threshold goes on at \"inf\"")
                        && n.ends_with("To get it, fit a new bank.")),
                "{notes:#?}"
            );
        }
        for base in [
            r#""type": "pa", "eps_outlier_threshold": 9.0"#,
            r#""type": "ewridge""#,
        ] {
            let mut s = wrapper(base);
            s.pin(Era::Released);
            assert_eq!(pin(&s), None, "{base}");
        }
    }

    #[test]
    fn every_key_is_listed() {
        let all = Pinned {
            min_settled_frac: Some(Num(0.0)),
            max_error_inflation: Some(Num(2.0)),
            drift_kind: Some(String::new()),
            drift_delta: Some(Num(0.5)),
            drift_threshold: Some(Span::Units(1.0)),
            drift_options: Some(DriftOptions::default()),
            conformal_rate: Some(ConformalRate::Auto),
            conformal_p_window_rows: Some(1),
            conformal_p_window_span: Some(Num(1.0)),
            resid_autocorr_lag: Some(1),
            average_eta: Some(AverageEtaPin::Fixed(Num(1.0))),
            arch_lm_lags: Some(1),
            white_interaction_terms: Some(true),
            ljung_box_lags: Some(1),
            memory_multiples: Some(BTreeMap::new()),
            ridge: Some(RidgePin::Absolute(FloatOrList::Float(Num(1.0)))),
            l2: Some(Num(1.0)),
            standardize: Some(false),
            schedule: Some(String::new()),
            learning_rate: Some(Num(1.0)),
            power: Some(Num(1.0)),
            shrinkage_target: Some(String::new()),
            measures: Some(Vec::new()),
            gamma: Some(GammaPin::Auto(Num(0.25))),
            reg_covar: Some(RegCovar::Scale),
            alpha: Some(AlphaPin::Auto),
            bandit_scale: Some(String::new()),
            limits: Some(BTreeMap::new()),
            split_test: Some(String::new()),
            mean_precision_prior: Some(Num(1.0)),
            prior_level: Some(String::new()),
            hac_kernel: Some(String::new()),
            error_inflation_form: Some(String::new()),
            selection_half_life: Some(SelectionMemory::Own),
            radius: Some(RadiusPin::Auto),
            iv_floor: Some(IvFloorPin::Pilot),
            refit_rule: Some(String::new()),
            leaf_prediction: Some(String::new()),
            window_lags_origin: Some(String::new()),
            rls_delta: Some(Num(1.0)),
            max_break_date_error: Some(Num(0.5)),
            warm_outlier_threshold: Some(Num(4.0)),
            bocpd_start: Some(String::new()),
            eps_outlier_threshold: Some(Num(1.0)),
            start_outlier_threshold: Some(Num(1.0)),
            outlier_parts: Some(String::new()),
        };
        let v = serde_json::to_value(&all).unwrap();
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        let mut listed = PINNED_KEYS.to_vec();
        listed.sort_unstable();
        assert_eq!(keys, listed);
    }

    /// PLAN 1141: load notices for internal pins with no user-facing keyword
    /// explain what stays as the saved file had it without naming a
    /// nonexistent setting or telling the reader to pass it in the spec;
    /// `rls_delta` names its real keyword `delta`; direct keyword pins keep
    /// naming their keyword.
    #[test]
    fn load_notes_never_name_nonexistent_settings() {
        let rls: Spec = serde_json::from_str(SPECS[1]).unwrap();
        let bag: Spec = serde_json::from_str(
            r#"{"name": "bag", "model": {"type": "online_bagging_regressor",
                "base": {"type": "rls"}}, "targets": ["y"], "features": ["x"], "half_life": 9.0}"#,
        )
        .unwrap();
        let v_old = serde_json::json!("old");
        let v_new = serde_json::json!("new");
        let internal = [
            (
                "conformal_p_window_span",
                "the default conformal p-value window span",
            ),
            ("memory_multiples", "the default diagnostic memory scaling"),
            ("bandit_scale", "the bandit's prior and width scaling"),
            ("refit_rule", "the initial refit rule"),
            (
                "window_lags_origin",
                "the windowed-lags state-cap accounting",
            ),
            (
                "bocpd_start",
                "the rule that makes the full covariance's prior",
            ),
            ("outlier_parts", "what outlier_threshold judges"),
        ];
        for (key, desc) in internal {
            let note = rls.moved_default_note(key, &v_old, &v_new);
            assert_eq!(
                note,
                format!(
                    "spec \"b\": {desc} stays at \"old\", as its state was saved; a new bank of this spec takes \"new\"."
                )
            );
            assert!(!note.contains(key), "{key}: {note}");
            assert!(!note.contains("Give "), "{key}: {note}");
        }
        let rls_note = rls.moved_default_note(
            "rls_delta",
            &serde_json::json!(1.0),
            &serde_json::json!(0.0),
        );
        assert_eq!(
            rls_note,
            "spec \"b\": delta goes on at 1.0, the value its state was saved with; a new bank of this spec takes 0.0. Give delta in the spec to choose."
        );
        assert!(!rls_note.contains("rls_delta"), "{rls_note}");
        let bag_note = bag.moved_default_note(
            "rls_delta",
            &serde_json::json!(1.0),
            &serde_json::json!(0.0),
        );
        assert_eq!(
            bag_note,
            "spec \"bag\": delta goes on at 1.0, the value its state was saved with; a new bank of this spec takes 0.0. Give delta in the base rls spec to choose."
        );
        assert!(!bag_note.contains("rls_delta"), "{bag_note}");
        // Direct keyword pins keep naming their keyword.
        for key in PINNED_KEYS {
            if internal.iter().any(|(k, _)| *k == key) || key == "rls_delta" {
                continue;
            }
            let note = rls.moved_default_note(key, &v_old, &v_new);
            let end = match key {
                "eps_outlier_threshold"
                | "start_outlier_threshold"
                | "max_break_date_error"
                | "warm_outlier_threshold" => "To get it, fit a new bank.".to_owned(),
                _ => format!("Give {key} in the spec to choose."),
            };
            assert_eq!(
                note,
                format!(
                    "spec \"b\": {key} goes on at \"old\", the value its state was saved with; a new bank of this spec takes \"new\". {end}"
                )
            );
        }
        // End-to-end through `moved_defaults()` for every internal pin that
        // differs between released and current defaults (`bandit_scale`,
        // `refit_rule`), plus `rls_delta` and synthetic overrides of
        // `conformal_p_window_span` and `memory_multiples`.
        let mut bandit: Spec = serde_json::from_str(SPECS[8]).unwrap();
        bandit.pin(Era::Released);
        let b_notes = bandit.moved_defaults();
        assert!(
            b_notes.iter().any(|n| n
                .contains("the bandit's prior and width scaling stays at \"absolute\"")
                && !n.contains("bandit_scale")
                && !n.contains("Give ")),
            "{b_notes:#?}"
        );
        let mut huber: Spec = serde_json::from_str(SPECS[18]).unwrap();
        huber.pin(Era::Released);
        let h_notes = huber.moved_defaults();
        assert!(
            h_notes
                .iter()
                .any(|n| n.contains("the initial refit rule stays at \"fixed\"")
                    && !n.contains("refit_rule")
                    && !n.contains("Give ")),
            "{h_notes:#?}"
        );
        let mut rls_rel: Spec = serde_json::from_str(SPECS[1]).unwrap();
        rls_rel.pin(Era::Released);
        let r_notes = rls_rel.moved_defaults();
        assert!(
            r_notes.iter().any(|n| n.contains("delta goes on at 1.0")
                && n.contains("Give delta in the spec")
                && !n.contains("rls_delta")),
            "{r_notes:#?}"
        );
        let mut span_spec: Spec = serde_json::from_str(SPECS[1]).unwrap();
        span_spec.pin(Era::Current);
        span_spec.pinned.as_mut().unwrap().conformal_p_window_span = Some(Num(123.0));
        let s_notes = span_spec.moved_defaults();
        assert_eq!(
            s_notes,
            vec![
                "spec \"b\": the default conformal p-value window span stays at 123.0, as its state was saved; a new bank of this spec takes 400.0."
            ]
        );
        let mut mem_spec: Spec = serde_json::from_str(SPECS[0]).unwrap();
        mem_spec.pin(Era::Current);
        mem_spec
            .pinned
            .as_mut()
            .unwrap()
            .memory_multiples
            .as_mut()
            .unwrap()
            .insert("calibration_half_life".into(), 9);
        let m_notes = mem_spec.moved_defaults();
        assert_eq!(m_notes.len(), 1, "{m_notes:#?}");
        assert!(
            m_notes[0].starts_with("spec \"a\": the default diagnostic memory scaling stays at ")
                && !m_notes[0].contains("memory_multiples")
                && !m_notes[0].contains("Give "),
            "{m_notes:#?}"
        );
    }
}
