//! The notice `half_space_trees` raises once when the first tumbling window
//! closes with feature values outside explicit `limits`
//! (`rheon_core::HalfSpaceTrees::take_limits_notice`).

use super::*;

/// The words: which explicit-limit feature fell outside its bounds, its
/// configured interval, and how to fix it.
pub(super) fn hst_limits_notice(spec: &Spec, oob: &rheon_core::LimitsOutOfRange) -> String {
    let name = spec
        .features
        .get(oob.first_feature)
        .map_or("", String::as_str);
    let (lo, hi) = oob.configured;
    let range = match (oob.below, oob.above) {
        (Some(b), Some(a)) => format!("spanned {b:.3} to {a:.3}"),
        (Some(b), None) => format!("reached {b:.3}"),
        (None, Some(a)) => format!("reached {a:.3}"),
        (None, None) => "fell outside".to_string(),
    };
    let others = match oob.n_features_out {
        0 | 1 => String::new(),
        2 => " (and 1 other feature)".to_string(),
        n => format!(" (and {} other features)", n - 1),
    };
    let pct = oob.oob_share * 100.0;
    format!(
        "in the first window, {pct:.1}% of the weight for feature {name:?}{others} {range}, \
         outside its configured limits ({lo:.3}, {hi:.3}), so out-of-range rows collapse onto \
         boundary leaves and anomaly scores can invert. Widen limits to cover the feature bulk, \
         or omit limits to learn robust quantile bounds from the first window."
    )
}
