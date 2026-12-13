//! Covariance shrinkage specification and target resolution for `ew_cov` and
//! `ew_class`. Split from `spec.rs` to keep it under the repository's file-size
//! cap.

use serde::{Deserialize, Serialize};

use super::pinned::Era;
use super::{ModelKind, Spec, words_refusal};

/// How a spec names its covariance shrinkage: `"ledoit_wolf"`, `"oas"`, or a
/// fixed intensity in `[0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ShrinkSpec {
    Intensity(f64),
    Name(String),
}

/// How a spec names its covariance shrinkage target: `"diagonal"` (`diag(S)`,
/// the default), `"identity"` (`μ I`), or a custom symmetric positive
/// semidefinite `k × k` matrix (only with a fixed shrinkage intensity).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ShrinkTargetSpec {
    Name(String),
    Matrix(Vec<Vec<f64>>),
}

impl Spec {
    pub(super) fn ex_shrinkage_target(&self) -> Option<String> {
        match &self.model {
            ModelKind::EwCov {
                shrinkage_target: Some(ShrinkTargetSpec::Name(s)),
                ..
            }
            | ModelKind::EwClass {
                shrinkage_target: Some(ShrinkTargetSpec::Name(s)),
                ..
            } => Some(s.clone()),
            _ => None,
        }
    }

    pub(super) fn put_shrinkage_target(&mut self, v: String) {
        match &mut self.model {
            ModelKind::EwCov {
                shrinkage_target, ..
            }
            | ModelKind::EwClass {
                shrinkage_target, ..
            } if shrinkage_target.is_none() => {
                *shrinkage_target = Some(ShrinkTargetSpec::Name(v));
            }
            _ => {}
        }
    }

    pub(super) fn has_matrix_shrinkage_target(&self) -> bool {
        matches!(
            &self.model,
            ModelKind::EwCov {
                shrinkage_target: Some(ShrinkTargetSpec::Matrix(_)),
                ..
            } | ModelKind::EwClass {
                shrinkage_target: Some(ShrinkTargetSpec::Matrix(_)),
                ..
            }
        )
    }

    pub(super) fn d_shrinkage_target(&self, era: Era) -> Option<String> {
        match &self.model {
            ModelKind::EwCov {
                shrinkage: Some(_),
                shrinkage_target: None,
                ..
            }
            | ModelKind::EwClass {
                shrinkage: Some(_),
                shrinkage_target: None,
                ..
            } => Some(match era {
                Era::Current => "diagonal".into(),
                Era::Released => "identity".into(),
            }),
            _ => None,
        }
    }

    /// The resolved named shrinkage target when the spec omits
    /// `shrinkage_target`: the pinned value, else `"diagonal"`.
    pub(crate) fn default_shrinkage_target(&self) -> &str {
        self.pins()
            .and_then(|p| p.shrinkage_target.as_deref())
            .unwrap_or("diagonal")
    }
}

/// The model's [`rheon_core::Shrinkage`] from a spec's `shrinkage` and
/// `shrinkage_target` (`"diagonal"`, `"identity"`, or a full `k × k` symmetric
/// PSD matrix for a fixed intensity), reading any pinned default when
/// `shrinkage_target` is omitted.
pub(crate) fn shrinkage_of(
    spec: &Spec,
    shrinkage: Option<&ShrinkSpec>,
    target: Option<&ShrinkTargetSpec>,
    k: usize,
) -> Result<Option<rheon_core::Shrinkage>, String> {
    let name = &spec.name;
    let Some(sh) = shrinkage else {
        return match target {
            Some(_) => Err(format!(
                "spec {name:?}: shrinkage_target needs shrinkage, but shrinkage is not set. \
                 Set shrinkage to \"ledoit_wolf\", \"oas\" or a number in [0, 1], or leave out \
                 shrinkage_target."
            )),
            None => Ok(None),
        };
    };
    let resolve_named_target = |word: &str| -> Result<bool, String> {
        match word {
            "diagonal" => Ok(true),
            "identity" => Ok(false),
            other => Err(format!(
                "spec {name:?}: {}",
                words_refusal("shrinkage_target", &["diagonal", "identity"], other)
            )),
        }
    };
    match sh {
        ShrinkSpec::Name(n) if n == "ledoit_wolf" || n == "oas" => {
            let is_lw = n == "ledoit_wolf";
            let is_diag = match target {
                None => resolve_named_target(spec.default_shrinkage_target())?,
                Some(ShrinkTargetSpec::Name(w)) => resolve_named_target(w)?,
                Some(ShrinkTargetSpec::Matrix(_)) => {
                    return Err(format!(
                        "spec {name:?}: a matrix shrinkage_target needs a fixed shrinkage, but \
                         shrinkage is {n:?}: its intensity is derived only for \"diagonal\" or \
                         \"identity\". Set shrinkage to a number, or set shrinkage_target to \
                         \"diagonal\" or \"identity\"."
                    ));
                }
            };
            Ok(Some(match (is_lw, is_diag) {
                (true, true) => rheon_core::Shrinkage::LedoitWolfDiag,
                (true, false) => rheon_core::Shrinkage::LedoitWolf,
                (false, true) => rheon_core::Shrinkage::OasDiag,
                (false, false) => rheon_core::Shrinkage::Oas,
            }))
        }
        ShrinkSpec::Name(n) => Err(format!(
            "spec {name:?}: shrinkage must be a number, \"ledoit_wolf\" or \"oas\", but it \
             is {n:?}. Use one of those."
        )),
        ShrinkSpec::Intensity(s) => match target {
            None => {
                let is_diag = resolve_named_target(spec.default_shrinkage_target())?;
                Ok(Some(if is_diag {
                    rheon_core::Shrinkage::FixedDiag { intensity: *s }
                } else {
                    rheon_core::Shrinkage::Fixed {
                        intensity: *s,
                        target: None,
                    }
                }))
            }
            Some(ShrinkTargetSpec::Name(w)) => {
                let is_diag = resolve_named_target(w)?;
                Ok(Some(if is_diag {
                    rheon_core::Shrinkage::FixedDiag { intensity: *s }
                } else {
                    rheon_core::Shrinkage::Fixed {
                        intensity: *s,
                        target: None,
                    }
                }))
            }
            Some(ShrinkTargetSpec::Matrix(rows)) => {
                let square = rows.len() == k && rows.iter().all(|r| r.len() == k);
                if !square {
                    return Err(format!(
                        "spec {name:?}: shrinkage_target must be a {k} by {k} matrix, one row a \
                         feature, but it has {} rows of {:?} numbers. Give one row for each \
                         feature, each with one number for each feature.",
                        rows.len(),
                        rows.iter().map(Vec::len).collect::<Vec<_>>()
                    ));
                }
                let mut packed = Vec::with_capacity(k * (k + 1) / 2);
                for (i, row) in rows.iter().enumerate() {
                    for (j, &v) in row.iter().enumerate().take(i + 1) {
                        if v != rows[j][i] {
                            return Err(format!(
                                "spec {name:?}: shrinkage_target must be symmetric, but its entry \
                                 ({i}, {j}) is {v} and ({j}, {i}) is {}. Give a covariance matrix \
                                 as the target.",
                                rows[j][i]
                            ));
                        }
                        packed.push(v);
                    }
                }
                Ok(Some(rheon_core::Shrinkage::Fixed {
                    intensity: *s,
                    target: Some(packed),
                }))
            }
        },
    }
}

/// The refusals of a spec's `shrinkage` and `shrinkage_target` for a model of
/// `k` features (`model` names it in the core's messages): the parameters' own
/// rules, the model's range and PSD check, and Ledoit and Wolf's intensity
/// under a window. Each begins with the spec's name.
pub(crate) fn shrinkage_refusals(
    spec: &Spec,
    model: &str,
    shrinkage: Option<&ShrinkSpec>,
    target: Option<&ShrinkTargetSpec>,
    k: usize,
    windowed: bool,
) -> Vec<String> {
    let name = &spec.name;
    let mut out = Vec::new();
    match shrinkage_of(spec, shrinkage, target, k) {
        Ok(Some(sh)) => {
            if let Err(e) = sh.validate(model, k) {
                let e = e.trim_start_matches(model).trim_start_matches(": ");
                out.push(format!("spec {name:?}: {e}"));
            }
            if windowed && sh.needs_fourth() {
                out.push(format!(
                    "spec {name:?}: window_size and shrinkage \"ledoit_wolf\" cannot both be set \
                     yet: the window does not cut the rows' fourth moments the intensity reads. \
                     Use shrinkage \"oas\" or a fixed intensity under a window, or leave out \
                     window_size."
                ));
            }
        }
        Ok(None) => {}
        Err(e) => out.push(e),
    }
    out
}
