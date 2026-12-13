//! `gmm`'s settings: a Gaussian mixture fitted by online EM
//! (`rheon_core::Gmm`), scikit-learn's `GaussianMixture` names.

use serde::{Deserialize, Serialize};

use super::Num;

/// `gmm`'s covariance floor: `"scale"` (`1e-6` times each feature's
/// start-buffer variance, or their mean under `"spherical"`), or an explicit
/// absolute variance floor (scikit-learn's meaning).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RegCovar {
    Scale,
    Absolute(Num),
}

impl Serialize for RegCovar {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Scale => s.serialize_str("scale"),
            Self::Absolute(n) => n.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for RegCovar {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = RegCovar;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a number, or \"scale\"")
            }

            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<RegCovar, E> {
                Ok(RegCovar::Absolute(Num(v)))
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<RegCovar, E> {
                Ok(RegCovar::Absolute(Num(v as f64)))
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<RegCovar, E> {
                Ok(RegCovar::Absolute(Num(v as f64)))
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<RegCovar, E> {
                if v == "scale" {
                    return Ok(RegCovar::Scale);
                }
                if let Some(n) = Num::from_word(v) {
                    return Ok(RegCovar::Absolute(n));
                }
                Err(E::custom(format!(
                    "must be a number or \"scale\", but it is {v:?}. Use one of those."
                )))
            }
        }
        d.deserialize_any(V)
    }
}

/// `gmm`'s settings. No targets: every column of interest goes in
/// `features`, and the outputs are the most responsible component, the
/// row's log-density, its Mahalanobis distance to that component and each
/// component's responsibility, read before the row is learned.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GmmSpec {
    /// The number of components, at least 1.
    pub n_components: usize,
    /// `"full"` (the default: a whole covariance a component), `"diag"`
    /// (its diagonal alone), `"spherical"` (one variance a component) or
    /// `"tied"` (one covariance every component shares).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance_type: Option<String>,
    /// Added to each covariance's diagonal; absent is `"scale"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reg_covar: Option<RegCovar>,
    /// The BIC margin by which the fit with `n_components` must beat the fit
    /// with one fewer before the model starts; absent is 10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_bic: Option<f64>,
    /// The seeded batch EM starts each try of the start runs, the best
    /// kept; absent is 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_init: Option<usize>,
    /// The seed of the start's k-means++ draws; absent is 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// The start's batch EM iterations at most; absent is 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iter: Option<u32>,
    /// The change in the start's mean log-likelihood at which its batch EM
    /// stops; absent is 1e-3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tol: Option<f64>,
    /// The bytes the start's buffer may hold in each group; absent is 256
    /// KiB. A buffer that reaches it without a start is withheld with its
    /// own reason and never forced to start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}
