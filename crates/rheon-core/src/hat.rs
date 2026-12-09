//! Hoeffding Adaptive Tree (`HatClassifier` and `HatRegressor`, Bifet and
//! Gavaldà 2009): online Hoeffding trees with per-node ADWIN drift detectors,
//! alternate subtrees grown in parallel on detected drift, statistical
//! swap-in or pruning once both subtrees pass `drift_window_threshold`, dead
//! subtree compaction, and strict per-group packed byte caps.

use crate::drift::{Adwin, AdwinCfg, AdwinRange};

pub mod classifier;
pub mod regressor;

pub use classifier::{HatClassifier, HatClassifierCfg, hat_clf_obs_reserve, hat_clf_struct_bytes};
pub use regressor::{HatRegressor, HatRegressorCfg, hat_reg_obs_reserve, hat_reg_struct_bytes};

/// Default ADWIN `max_width` inside Hoeffding Adaptive Tree node detectors
/// (2048 rows bounds each detector to at most 10 levels at `M = 5`).
pub const DEFAULT_HAT_ADWIN_MAX_WIDTH: u64 = 2048;

/// Default ADWIN `max_buckets` inside Hoeffding Adaptive Tree node detectors.
pub const DEFAULT_HAT_ADWIN_MAX_BUCKETS: usize = 5;

/// Minimum ADWIN `max_width` accepted by HAT configs.
pub const MIN_HAT_ADWIN_MAX_WIDTH: u64 = 32;

/// Build an [`AdwinCfg`] for one HAT node detector.
#[inline]
pub(crate) fn hat_adwin_cfg(delta: f64, max_width: u64, range: AdwinRange) -> AdwinCfg {
    AdwinCfg {
        delta,
        clock: 32,
        max_buckets: DEFAULT_HAT_ADWIN_MAX_BUCKETS,
        min_window_length: 5,
        grace_period: 10,
        max_width,
        restart: true,
        range,
    }
}

/// Packed worst-case byte reserve of one HAT node [`Adwin`] detector.
#[inline]
pub(crate) fn hat_adwin_bytes(max_width: u64, extents: bool) -> u64 {
    Adwin::state_bytes_with(max_width, DEFAULT_HAT_ADWIN_MAX_BUCKETS, extents)
}

/// Validate drift-adaptation settings shared by [`HatClassifierCfg`] and
/// [`HatRegressorCfg`].
pub(crate) fn validate_hat_drift(
    k_name: &str,
    drift_delta: f64,
    switch_significance: f64,
    drift_window_threshold: u64,
    adwin_max_width: u64,
    no: &mut crate::Refusals,
) {
    if !(drift_delta.is_finite() && drift_delta > 0.0 && drift_delta < 1.0) {
        no.refuse(format!(
            "{k_name}: drift_delta must be finite, above 0 and below 1, but it is {drift_delta}. \
             Set drift_delta to a confidence such as 0.002."
        ));
    }
    if !(switch_significance.is_finite() && switch_significance > 0.0 && switch_significance < 1.0)
    {
        no.refuse(format!(
            "{k_name}: switch_significance must be finite, above 0 and below 1, but it is \
             {switch_significance}. Set switch_significance to a level such as 0.05."
        ));
    }
    if drift_window_threshold == 0 {
        no.refuse(format!(
            "{k_name}: drift_window_threshold must be at least 1, but it is 0. Set \
             drift_window_threshold to the observations required before testing an alternate \
             subtree, such as 300."
        ));
    }
    if adwin_max_width < MIN_HAT_ADWIN_MAX_WIDTH {
        no.refuse(format!(
            "{k_name}: adwin_max_width must be at least {MIN_HAT_ADWIN_MAX_WIDTH}, but it is \
             {adwin_max_width}. Raise adwin_max_width to at least {MIN_HAT_ADWIN_MAX_WIDTH}."
        ));
    }
}
