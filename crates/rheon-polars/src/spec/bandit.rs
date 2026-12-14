//! A `bandit` spec: its settings, validation helpers, and the
//! [`rheon_core::BanditCfg`] it builds under a decay and Philox coordinates.

use serde::{Deserialize, Serialize};

use super::{ModelKind, Num, Spec};

/// A `bandit` exploration scale: a non-negative finite number of posterior
/// standard deviations (`Fixed`), or `"auto"` (simultaneous Student-t upper
/// quantile `t_{nu}(1 - (1 - confidence) / (2 * K))`, `linucb`'s default).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AlphaPin {
    Fixed(Num),
    Auto,
}

impl Serialize for AlphaPin {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Fixed(n) => n.serialize(s),
            Self::Auto => s.serialize_str("auto"),
        }
    }
}

impl<'de> Deserialize<'de> for AlphaPin {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = AlphaPin;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("alpha as a non-negative finite number, or \"auto\"")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<AlphaPin, E> {
                Ok(AlphaPin::Fixed(Num(v)))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<AlphaPin, E> {
                Ok(AlphaPin::Fixed(Num(v as f64)))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<AlphaPin, E> {
                Ok(AlphaPin::Fixed(Num(v as f64)))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<AlphaPin, E> {
                if v == "auto" {
                    return Ok(AlphaPin::Auto);
                }
                Num::from_word(v).map(AlphaPin::Fixed).ok_or_else(|| {
                    E::custom(format!(
                        "must be a number or \"auto\", but it is {v:?}. Use one of those."
                    ))
                })
            }
        }
        d.deserialize_any(V)
    }
}

/// Contextual bandit (`rheon_core::Bandit`) settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BanditSpec {
    /// Ordered arm names (`>= 2` unique non-empty names).
    pub arms: Vec<String>,
    /// Policy word: `"linucb"` (default), `"lints"`, or `"epsilon_greedy"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<String>,
    /// Exploration scale in posterior standard deviations (`>= 0` or `"auto"`
    /// for `"linucb"`): defaults to `"auto"` (simultaneous Student-t upper
    /// quantile `t_{nu}(1 - (1 - confidence) / (2 * K))`) for `"linucb"` and
    /// `1.0` for `"lints"`. Refused when `policy = "epsilon_greedy"`, and
    /// `"auto"` is refused for `"lints"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<AlphaPin>,
    /// Simultaneous confidence level in `(0, 1)` for `policy = "linucb"` when
    /// `alpha` is absent or `"auto"` (default `0.95`). Refused outside `(0, 1)`,
    /// beside an explicit numeric `alpha`, or for policies other than `"linucb"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    /// Uniform exploration probability in `[0, 1]` for `"epsilon_greedy"`; default `0.1`.
    /// Refused when `policy` is `"linucb"` or `"lints"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon: Option<f64>,
    /// Per-arm ridge prior in pseudo-rows of information (`ridge > 0`); default `1.0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ridge: Option<f64>,
    /// Philox4x64-10 draw stream seed; default `0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// State budget in bytes per group; default 256 KiB, at most the run's max_total_bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

/// The words `policy` takes.
pub fn policy_of(word: Option<&str>) -> Result<rheon_core::BanditPolicy, String> {
    use rheon_core::BanditPolicy as P;
    match word {
        None | Some("linucb") => Ok(P::Linucb),
        Some("lints") => Ok(P::Lints),
        Some("epsilon_greedy") => Ok(P::EpsilonGreedy),
        Some(other) => Err(format!(
            "bandit: policy must be \"linucb\", \"lints\" or \"epsilon_greedy\", but it is \
             {other:?}. Use one of those words."
        )),
    }
}

/// True when `spec` uses `"epsilon_greedy"` (the policy that emits `p_arm`).
pub fn is_epsilon_greedy(b: &BanditSpec) -> bool {
    b.policy.as_deref() == Some("epsilon_greedy")
}

/// Validate `BanditSpec`-specific constraints that sit above `BanditCfg::validate`.
pub(super) fn validate_bandit(spec: &Spec, b: &BanditSpec, no: &mut rheon_core::Refusals) {
    let name = &spec.name;
    if b.arms.len() < 2 {
        no.refuse(format!(
            "spec {name:?}: arms must list at least 2 arms, but it lists {}. Name at least two \
             arms in arms.",
            b.arms.len()
        ));
    }
    let mut seen = std::collections::HashSet::new();
    for a in &b.arms {
        if a.is_empty() {
            no.refuse(format!(
                "spec {name:?}: arms contains an empty arm name. Give every arm a non-empty name."
            ));
        }
        if a.contains('\0') {
            no.refuse(format!(
                "spec {name:?}: arm {a:?} holds a NUL character (\\0), which no column name of \
                 an Arrow export can hold. Rename the arm."
            ));
        }
        if !seen.insert(a.as_str()) {
            no.refuse(format!(
                "spec {name:?}: arms lists {a:?} more than once. Name each arm once in arms."
            ));
        }
    }
    if spec.targets.len() != 2 {
        no.refuse(format!(
            "spec {name:?}: bandit needs both reward and arm columns (2 target slots), but has \
             {}. Set both reward and arm.",
            spec.targets.len()
        ));
    }
    match policy_of(b.policy.as_deref()) {
        Ok(rheon_core::BanditPolicy::EpsilonGreedy) => {
            if b.alpha.is_some() {
                no.refuse(format!(
                    "spec {name:?}: alpha does not apply to policy=\"epsilon_greedy\", which explores \
                     uniformly with probability epsilon. Leave alpha out, or use policy=\"linucb\" \
                     or policy=\"lints\"."
                ));
            }
        }
        Ok(rheon_core::BanditPolicy::Lints) => {
            if b.epsilon.is_some() {
                no.refuse(format!(
                    "spec {name:?}: epsilon does not apply to policy=\"lints\", which explores \
                     using alpha. Leave epsilon out, or use policy=\"epsilon_greedy\"."
                ));
            }
            if matches!(b.alpha, Some(AlphaPin::Auto)) {
                no.refuse(format!(
                    "spec {name:?}: alpha=\"auto\" applies only to policy=\"linucb\", not \
                     policy=\"lints\". Set alpha to a non-negative finite number, or leave it out \
                     for the default 1."
                ));
            }
        }
        Ok(rheon_core::BanditPolicy::Linucb) => {
            if b.epsilon.is_some() {
                no.refuse(format!(
                    "spec {name:?}: epsilon does not apply to policy=\"linucb\", which explores \
                     using alpha. Leave epsilon out, or use policy=\"epsilon_greedy\"."
                ));
            }
        }
        Err(e) => no.refuse(format!(
            "spec {name:?}: {}",
            e.trim_start_matches("bandit: ")
        )),
    }
    if let Some(crate::spec::FloatOrList::List(_)) = &spec.min_weight {
        no.refuse(format!(
            "spec {name:?}: min_weight must be a single number for bandit, not a list. Give one \
             min_weight threshold."
        ));
    }
    if spec.emit_target_weight {
        no.refuse(format!(
            "spec {name:?}: emit_target_weight does not apply to bandit, which reports one shared \
             weight_sum. Leave emit_target_weight out."
        ));
    }
}

/// Build a [`rheon_core::BanditCfg`] for `spec` under `decay` and Philox coordinates.
pub fn bandit_cfg(
    spec: &Spec,
    decay: rheon_core::Decay,
    group_hash: u64,
    slot: u64,
) -> Result<rheon_core::BanditCfg, String> {
    let ModelKind::Bandit(b) = &spec.model else {
        return Err(format!(
            "bandit_cfg: spec {:?} is a {} spec, not a bandit spec. Pass a bandit spec.",
            spec.name,
            spec.model.kind_name()
        ));
    };
    let policy = policy_of(b.policy.as_deref())?;
    let scale_free = spec.bandit_scale_free();
    let resolved_alpha = b.alpha.or_else(|| spec.pins().and_then(|p| p.alpha));
    let (alpha, alpha_auto) = match policy {
        rheon_core::BanditPolicy::EpsilonGreedy => (1.0, false),
        rheon_core::BanditPolicy::Lints => match resolved_alpha {
            Some(AlphaPin::Fixed(n)) => (n.0, false),
            Some(AlphaPin::Auto) => (0.0, true),
            None => (1.0, false),
        },
        rheon_core::BanditPolicy::Linucb => match resolved_alpha {
            Some(AlphaPin::Fixed(n)) => (n.0, false),
            Some(AlphaPin::Auto) => (0.0, true),
            None if scale_free => (0.0, true),
            None => (1.0, false),
        },
    };
    let cfg = rheon_core::BanditCfg {
        n_features: spec.k(),
        n_arms: b.arms.len(),
        fit_intercept: spec.fit_intercept,
        decay,
        policy,
        alpha,
        epsilon: b.epsilon.unwrap_or(0.1),
        ridge: b.ridge.unwrap_or(1.0),
        min_weight: spec.min_periods_or_default(),
        seed: b.seed.unwrap_or(0),
        group_hash,
        slot,
        max_state_bytes: spec.model_state_cap(),
        alpha_auto,
        scale_free,
        confidence: b.confidence,
    };
    cfg.validate()?;
    Ok(cfg)
}
