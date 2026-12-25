//! Adaptive Random Forest (`ArfClassifier` and `ArfRegressor`, Gomes et al.
//! 2017, 2018): online Hoeffding-tree ensembles with Philox Poisson bagging,
//! per-leaf random feature subspaces, per-tree ADWIN warning and drift
//! detection with background replacement trees, and strict per-group packed
//! byte caps.
//!
//! **One-sided detectors.** A member's warning and drift detectors act only
//! when their cut finds a higher mean error in the newer part
//! ([`error_rose`]), as the reference implementation's change detector does.
//! A cut to a lower error is the tree converging. river acts on a cut either
//! way. On a stationary 3-class stream in 4 features (5 runs of 20,000 rows,
//! 10 trees), it replaced 41 trees and erred 0.084 against 0.075 without
//! detectors; one-sided, it replaced none.
//!
//! **Portability.** Subspace sizing (`ArfMaxFeatures::Log2`), tree split
//! bounds, and Philox draws use pure-Rust `libm` (`log2`) so discrete subspace
//! counts, split thresholds, drift flags, and saved states match bit for bit
//! across macOS, Linux, and Windows.

use serde::{Deserialize, Serialize};

use crate::drift::{Adwin, AdwinCfg, AdwinRange};

#[cfg(test)]
mod budget_tests;
pub mod classifier;
pub mod regressor;

pub use classifier::{ArfClassifier, ArfClassifierCfg, arf_clf_obs_reserve, arf_clf_struct_bytes};
pub use regressor::{ArfRegressor, ArfRegressorCfg, arf_reg_obs_reserve, arf_reg_struct_bytes};

/// Default ADWIN `max_width` inside Adaptive Random Forest detectors (2048 rows
/// gives at most 10 levels at `M = 5`, bounding each detector to ~1.1-2.2 KiB).
pub const DEFAULT_ARF_ADWIN_MAX_WIDTH: u64 = 2048;

/// Default ADWIN `max_buckets` inside Adaptive Random Forest detectors.
pub const DEFAULT_ARF_ADWIN_MAX_BUCKETS: usize = 5;

/// Minimum ADWIN `max_width` accepted by ARF configs (must allow scans past
/// ADWIN's grace period of 10 and two `min_window_length = 5` sub-windows).
pub const MIN_ARF_ADWIN_MAX_WIDTH: u64 = 32;

/// Number of random features evaluated at each leaf in an Adaptive Random
/// Forest tree (Gomes et al. 2017).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArfMaxFeatures {
    /// `round(sqrt(n_features))`, clamped to `1..=n_features` (default).
    #[default]
    Sqrt,
    /// `round(log2(n_features))`, clamped to `1..=n_features`.
    Log2,
    /// All `n_features` features (disables feature subspacing).
    All,
    /// Fixed number of features per leaf (`1..=n_features`).
    Count(usize),
    /// Fraction of features per leaf in `(0, 1]`, rounded and clamped to `1..=n_features`.
    Fraction(f64),
}

impl ArfMaxFeatures {
    /// Resolve to a concrete subspace size in `1..=n_features`.
    #[inline]
    pub fn resolve(self, n_features: usize) -> usize {
        if n_features == 0 {
            return 0;
        }
        let raw = match self {
            Self::Sqrt => (n_features as f64).sqrt().round() as usize,
            Self::Log2 => libm::log2(n_features as f64).round() as usize,
            Self::All => n_features,
            Self::Count(m) => m,
            Self::Fraction(f) => ((n_features as f64) * f).round() as usize,
        };
        raw.clamp(1, n_features)
    }

    pub(crate) fn validate(self, k_name: &str, n_features: usize, no: &mut crate::Refusals) {
        match self {
            Self::Sqrt | Self::Log2 | Self::All => {}
            Self::Count(m) => {
                if m == 0 {
                    no.refuse(format!(
                        "{k_name}: max_features must be at least 1, but it is 0. Set \
                         max_features to a positive count or \"sqrt\"."
                    ));
                } else if n_features > 0 && m > n_features {
                    no.refuse(format!(
                        "{k_name}: max_features must be at most {n_features}, but it is {m}. \
                         Lower max_features to at most {n_features}."
                    ));
                }
            }
            Self::Fraction(f) => {
                if !(f.is_finite() && f > 0.0 && f <= 1.0) {
                    no.refuse(format!(
                        "{k_name}: max_features fraction must be finite, above 0 and at most 1, \
                         but it is {f}. Set max_features to a share in (0, 1] or \"sqrt\"."
                    ));
                }
            }
        }
    }
}

/// Prediction aggregation rule across trees in [`ArfRegressor`] (Gomes et al.
/// 2018).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArfAggregation {
    /// Median of member predictions (weighted median when `weighted_vote` is
    /// enabled; default, matching Gomes et al. 2018).
    #[default]
    Median,
    /// Mean of member predictions (error-weighted mean when `weighted_vote` is
    /// enabled).
    Mean,
}

impl ArfAggregation {
    pub fn name(self) -> &'static str {
        match self {
            Self::Median => "median",
            Self::Mean => "mean",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "median" => Ok(Self::Median),
            "mean" => Ok(Self::Mean),
            other => Err(format!(
                "aggregation must be \"median\" or \"mean\", but it is {other:?}. Use one of \
                 those words."
            )),
        }
    }
}

/// Build an [`AdwinCfg`] for one ARF member detector.
#[inline]
pub(crate) fn arf_adwin_cfg(delta: f64, max_width: u64, range: AdwinRange) -> AdwinCfg {
    AdwinCfg {
        delta,
        clock: 32,
        max_buckets: DEFAULT_ARF_ADWIN_MAX_BUCKETS,
        min_window_length: 5,
        grace_period: 10,
        max_width,
        restart: true,
        range,
    }
}

/// Packed worst-case byte reserve of one ARF [`Adwin`] detector.
#[inline]
pub(crate) fn arf_adwin_bytes(max_width: u64, extents: bool) -> u64 {
    Adwin::state_bytes_with(max_width, DEFAULT_ARF_ADWIN_MAX_BUCKETS, extents)
}

/// Validate ARF detector settings shared by classifier and regressor.
/// Feed one error to a member's warning or drift detector and say whether
/// the error rose: a cut whose newer part has a higher mean error than the
/// window had before the row. A cut the other way is the tree converging;
/// the detector restarts and the member keeps its tree. This is the
/// reference implementation's change detector (MOA's `ADWINChangeDetector`,
/// which Gomes et al. ran); river acts on a cut either way.
pub(crate) fn error_rose(dd: &mut Adwin, err: f64) -> bool {
    let before = dd.estimation();
    let (changed, after) = dd.update_estimated(err);
    changed && after > before
}

pub(crate) fn validate_detectors(
    k_name: &str,
    adwin_delta: Option<f64>,
    warning_delta: Option<f64>,
    adwin_max_width: u64,
    no: &mut crate::Refusals,
) {
    if let Some(d) = adwin_delta
        && !(d.is_finite() && d > 0.0 && d < 1.0)
    {
        no.refuse(format!(
            "{k_name}: adwin_delta must be finite, above 0 and below 1, but it is {d}. Set \
             adwin_delta to a confidence such as 0.001 or leave it out."
        ));
    }
    if let Some(w) = warning_delta
        && !(w.is_finite() && w > 0.0 && w < 1.0)
    {
        no.refuse(format!(
            "{k_name}: warning_delta must be finite, above 0 and below 1, but it is {w}. Set \
             warning_delta to a confidence such as 0.01 or leave it out."
        ));
    }
    if let (Some(d), Some(w)) = (adwin_delta, warning_delta)
        && d.is_finite()
        && w.is_finite()
        && d > 0.0
        && d < 1.0
        && w > 0.0
        && w < 1.0
        && w < d
    {
        no.refuse(format!(
            "{k_name}: warning_delta ({w}) must be at least adwin_delta ({d}) so warnings fire \
             before drift. Raise warning_delta or lower adwin_delta."
        ));
    }
    if (adwin_delta.is_some() || warning_delta.is_some())
        && adwin_max_width < MIN_ARF_ADWIN_MAX_WIDTH
    {
        no.refuse(format!(
            "{k_name}: adwin_max_width must be at least {MIN_ARF_ADWIN_MAX_WIDTH}, but it is \
             {adwin_max_width}. Raise adwin_max_width to at least {MIN_ARF_ADWIN_MAX_WIDTH}."
        ));
    }
}

#[cfg(test)]
#[path = "arf/mutant_tests.rs"]
mod mutant_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// A member's detector acts only on a rise in its error: the same step
    /// down, then up, cuts both times, and only the rise counts.
    #[test]
    fn only_a_rise_in_the_error_is_a_change() {
        let cfg = ArfRegressorCfg::default();
        let mut dd = Adwin::new(arf_adwin_cfg(
            cfg.adwin_delta.unwrap(),
            cfg.adwin_max_width,
            AdwinRange::Window,
        ));
        let mut falls = 0;
        for i in 0..400 {
            let e = if i < 200 { 1.0 } else { 0.0 };
            let before = dd.estimation();
            let (changed, after) = dd.clone().update_estimated(e);
            falls += usize::from(changed && after < before);
            assert!(!error_rose(&mut dd, e), "a fall was a change at row {i}");
        }
        assert!(
            falls > 0,
            "the fall was never cut, so the test shows nothing"
        );
        let rises = (0..400).filter(|_| error_rose(&mut dd, 1.0)).count();
        assert!(rises > 0, "the rise was never cut");
    }
}
