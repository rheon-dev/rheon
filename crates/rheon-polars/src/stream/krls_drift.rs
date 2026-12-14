//! The one-time notice `krls` raises when an active feature's post-freeze
//! variance ratio `max(v_now / v_frozen, v_frozen / v_now)` exceeds
//! `scale_drift_factor` (`rheon_core::Krls::take_scale_drift_notice`).

use super::*;

/// The words: which feature drifted past `scale_drift_factor`, by how much,
/// and how to respond.
pub(super) fn krls_drift_notice(spec: &Spec, drift: &rheon_core::ScaleDriftNotice) -> String {
    let name = spec
        .features
        .get(drift.first_feature)
        .map_or("", String::as_str);
    let others = match drift.n_features_drifted {
        0 | 1 => String::new(),
        2 => " (and 1 other feature)".to_string(),
        n => format!(" (and {} other features)", n - 1),
    };
    let ratio = drift.max_ratio;
    let threshold = drift.threshold;
    format!(
        "after freezing per-feature kernel scales, feature {name:?}{others} reached a variance \
         ratio of {ratio:.2}x relative to its frozen scale, past scale_drift_factor={threshold:.2}, \
         so the frozen kernel length scale may no longer match the stream. Standardize features \
         upstream or set an explicit gamma, raise scale_drift_factor, or set \
         scale_drift_factor=inf to silence this warning."
    )
}
