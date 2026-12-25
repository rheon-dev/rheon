//! `KnnRegressor` and `KnnClassifier`: k nearest neighbors over the learned
//! rows of a window, the bank's `knn_regressor` and `knn_classifier`.
//!
//! **The window.** The rows learned before the row, of positive weight, held
//! whole (features, targets, weight): the last `window_rows` of them, or
//! those of the last `window_size` of the clock (`window_clock`), whose edge
//! `closed` decides. A row's place in the window is its own stamp, so a row
//! learned late (under a `label_clock`) sits among the rows of its time and
//! leaves by it. A window is required: it is what bounds the state.
//!
//! **The scale.** Distances are taken on the features divided by a scale
//! `s_j`: the one given (`scale`), or the window's own standard deviation
//! read at the row from the rows it holds, at their weights `ω_i`:
//!
//! ```text
//! m_j = Σ ω_i x_ij / Σ ω_i       s_j = sqrt(Σ ω_i (x_ij - m_j)² / Σ ω_i)
//! s_j = 1 where every row holds the same x_ij (scikit-learn's StandardScaler)
//! ```
//!
//! **The neighbors.** Of the window's rows where target `t` is present, the
//! `k = n_neighbors` with the smallest distance to the row's features
//! (`d_i = sqrt(Σ_j ((x_j - x_ij) / s_j)²)`, or `Σ_j |x_j - x_ij| / s_j`
//! under `metric = "manhattan"`); among equal distances the row earlier in
//! the window comes first, as river's `LazySearch` orders them. With fewer
//! than `k` such rows the target is withheld (the window does not hold the
//! neighbors its estimate is defined by), as scikit-learn refuses
//! `n_neighbors` above the rows fitted.
//!
//! **The estimate.** Each neighbor weighs `a_i = ω_i v_i`, its row weight
//! decayed to the row, `ω_i = w_i 0.5^(age_i / half_life)` (`w_i` without a
//! decay), times its distance weight `v_i`: 1 under `weights = "uniform"`,
//! `1 / d_i` under `"distance"`, where a neighbor at distance 0 takes
//! weight 1 and every other 0 (scikit-learn's rule). Then
//!
//! ```text
//! regressor:   pred_t = Σ a_i y_it / Σ a_i
//! classifier:  p_c = Σ_{y_i = c} a_i / Σ a_i,   class = argmax_c p_c (the first on a tie)
//! ```
//!
//! scikit-learn's `KNeighborsRegressor` / `KNeighborsClassifier` fitted on the
//! window's rows (scaled the same way) at unit weights and no decay.
//!
//! **The neighbor-only RBF** (`aggregation = "rbf"`, the regressor's): the
//! radial basis interpolant through the `k` neighbors alone, scipy's
//! `RBFInterpolator(neighbors=k)`, on the scaled features `z = x / s`:
//!
//! ```text
//! f(z) = Σ_i c_i φ(ε ||z - z_i||) + Σ_l b_l p_l((z - shift) / half_range)
//! [Φ + diag(λ_i)   P] [c]   [y]
//! [Pᵀ              0] [b] = [0]          λ_i = smoothing · mean(ω) / ω_i
//! ```
//!
//! with `p_l` the monomials up to `degree`, and `shift` and `half_range` the
//! neighbors' midrange and half range per feature (1 where it is 0). The
//! smoothing of a neighbor is divided by its relative weight, so a weighted
//! ridge: at `smoothing = 0` the interpolant passes through every neighbor
//! and the weights do not enter. A system that is singular at the rounding
//! (two neighbors at one point under no smoothing) withholds the target as
//! not identified.
//!
//! **`n_eff`** (hard rule 8) is the window's weight before the row's update
//! and its decay; each target keeps its own over the rows it was present on
//! (the classifier's: the labeled rows).
//!
//! **The cost.** A row is a scan of the window, `O(W p)`, the scale's two
//! passes included, and a selection of `k` per target, `O(W)`; the RBF adds
//! a dense solve of `k + m` unknowns (`m` monomials), `O((k + m)³)`. The
//! state is the window's rows, `8 (p + t + 1)` bytes each and a stamp under a
//! clock window: a `window_rows` window's bytes are fixed and checked at the
//! call, a clock window's are checked as the rows go in (the first row past
//! half of `max_state_bytes` is said, and a row that would pass it is not
//! learned, nor any after it).

use serde::{Deserialize, Serialize};

use crate::{Decay, WindowClosed};

mod classifier;
mod rbf;
mod regressor;
mod window;

pub use classifier::{KnnClassifier, KnnClassifierCfg};
pub use rbf::{RbfCfg, RbfKernel};
pub use regressor::{KnnAggregation, KnnRegressor, KnnRegressorCfg};

/// How a neighbor's distance weighs it: scikit-learn's `weights`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnnWeights {
    /// Every neighbor alike (its row weight and decay only).
    #[default]
    Uniform,
    /// By the inverse of its distance; a neighbor at distance 0 alone.
    Distance,
}

impl KnnWeights {
    pub fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Distance => "distance",
        }
    }

    pub fn parse(kind: &str, s: Option<&str>) -> Result<Self, String> {
        match s {
            None | Some("uniform") => Ok(Self::Uniform),
            Some("distance") => Ok(Self::Distance),
            Some(other) => Err(format!(
                "{kind}: weights must be \"uniform\" or \"distance\", but it is {other:?}. Use \
                 one of those words."
            )),
        }
    }
}

/// The distance between two rows' scaled features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnnMetric {
    /// `sqrt(Σ_j (Δ_j / s_j)²)`.
    #[default]
    Euclidean,
    /// `Σ_j |Δ_j| / s_j`.
    Manhattan,
}

impl KnnMetric {
    pub fn name(self) -> &'static str {
        match self {
            Self::Euclidean => "euclidean",
            Self::Manhattan => "manhattan",
        }
    }

    pub fn parse(kind: &str, s: Option<&str>) -> Result<Self, String> {
        match s {
            None | Some("euclidean") => Ok(Self::Euclidean),
            Some("manhattan") => Ok(Self::Manhattan),
            Some(other) => Err(format!(
                "{kind}: metric must be \"euclidean\" or \"manhattan\", but it is {other:?}. \
                 Use one of those words."
            )),
        }
    }
}

/// The settings both k-nearest-neighbor models share.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnnCfg {
    /// The features distances are taken on (`>= 1`).
    pub n_features: usize,
    /// The neighbors an estimate reads, `k` (`>= 1`; 5 by default).
    pub n_neighbors: usize,
    /// How a neighbor's distance weighs it.
    pub weights: KnnWeights,
    /// The distance.
    pub metric: KnnMetric,
    /// Each feature's scale; `None` reads the window's own standard
    /// deviation at the row.
    pub scale: Option<Vec<f64>>,
    /// A target's prediction is withheld while its weight is below this.
    pub min_weight: f64,
    /// Keep the last this many rows of positive weight alone.
    pub window_rows: Option<usize>,
    /// Keep the rows of the last this many clock units alone.
    pub window_clock: Option<f64>,
    /// Which edge of `window_clock` holds a row exactly that old.
    pub closed: WindowClosed,
    /// The decay on the model's clock: `Halflife(inf)` (none) by default.
    pub decay: Decay,
    /// The bytes a group's state may hold; `None` is 256 KB.
    pub max_state_bytes: Option<u64>,
}

impl Default for KnnCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_neighbors: 5,
            weights: KnnWeights::Uniform,
            metric: KnnMetric::Euclidean,
            scale: None,
            min_weight: 0.0,
            window_rows: Some(50),
            window_clock: None,
            closed: WindowClosed::Right,
            decay: Decay::Halflife(f64::INFINITY),
            max_state_bytes: None,
        }
    }
}

impl KnnCfg {
    pub fn cap(&self) -> u64 {
        self.max_state_bytes
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    /// Whether the decay forgets at all.
    pub fn decays(&self) -> bool {
        self.decay.decays()
    }

    /// The bytes a window row takes: its features, a value a target, its
    /// kept weight, and its stamp under a clock window.
    pub fn row_bytes(&self, n_targets: usize) -> u64 {
        let stamp = if self.window_clock.is_some() {
            std::mem::size_of::<crate::Stamp>() as u64
        } else {
            0
        };
        8 * (self.n_features as u64 + n_targets as u64 + 1) + stamp
    }

    /// The settings' checks, `kind` naming the model in each refusal.
    pub(crate) fn validate(&self, kind: &str, n_targets: usize) -> Result<(), String> {
        if self.n_features == 0 {
            return Err(format!(
                "{kind}: it needs at least one feature, a column the distance between rows is \
                 taken on. Name the columns in features."
            ));
        }
        if self.n_neighbors == 0 {
            return Err(format!(
                "{kind}: n_neighbors must be at least 1, but it is 0. Give the number of \
                 neighbors an estimate reads."
            ));
        }
        if let Some(s) = &self.scale {
            if s.len() != self.n_features {
                return Err(format!(
                    "{kind}: scale gives {} values for {} features. Give one scale a feature, \
                     or leave scale out to read the window's own.",
                    s.len(),
                    self.n_features
                ));
            }
            if let Some(v) = s.iter().find(|v| !(v.is_finite() && **v > 0.0)) {
                return Err(format!(
                    "{kind}: each scale must be above 0 and finite, but one is {v}. Give the \
                     spread each feature's distance is divided by."
                ));
            }
        }
        crate::model::check_min_weight(kind, self.min_weight)?;
        self.decay.check().map_err(|e| format!("{kind}: {e}"))?;
        match (self.window_rows, self.window_clock) {
            (None, None) => {
                return Err(format!(
                    "{kind}: it needs a window, window_rows or window_size, which bounds the \
                     rows it holds and searches. Give one of them."
                ));
            }
            (Some(_), Some(_)) => {
                return Err(format!(
                    "{kind}: window_rows and window_size are each a window, and only one can \
                     decide which rows are searched. Give window_rows or window_size, not both."
                ));
            }
            _ => {}
        }
        if self.closed == WindowClosed::Both && self.window_clock.is_none() {
            return Err(format!(
                "{kind}: closed = \"both\" names the edge of window_size, which is not given. \
                 Give window_size, or leave closed out."
            ));
        }
        if let Some(n) = self.window_rows
            && n < self.n_neighbors
        {
            return Err(format!(
                "{kind}: window_rows ({n}) is below n_neighbors ({}), so the window never holds \
                 the neighbors an estimate reads. Give window_rows at least n_neighbors.",
                self.n_neighbors
            ));
        }
        if let Some(d) = self.window_clock
            && !(d > 0.0 && d.is_finite())
        {
            return Err(format!(
                "{kind}: window_size must be above 0 and finite, but it is {d}. Give the span of \
                 the clock the window keeps."
            ));
        }
        crate::clock_span::check_max_state_bytes(kind, self.max_state_bytes)?;
        let (most, cap) = (self.fixed_bytes(n_targets), self.cap());
        if most > cap {
            let raise = format!(", or {}", crate::cap_words::raise_at_least_clause(most));
            return Err(format!(
                "{kind}: a group's window may hold {most} bytes, past {cap_w0}. Shorten \
                 window_rows, or take fewer features or targets in this spec{raise}.",
                cap_w0 = crate::cap_words::cap_bare(cap)
            ));
        }
        Ok(())
    }

    /// The bytes the settings fix: the header, a weight a target, and a
    /// row window at its fullest.
    pub fn fixed_bytes(&self, n_targets: usize) -> u64 {
        // Saturating: a row count whose bytes pass `u64` is past every cap.
        (std::mem::size_of::<window::KnnWindow>() as u64)
            .saturating_add(16 * n_targets as u64)
            .saturating_add(8 * self.n_features as u64)
            .saturating_add(
                self.window_rows
                    .map_or(0, |n| (n as u64).saturating_mul(self.row_bytes(n_targets))),
            )
    }
}

#[cfg(test)]
#[path = "knn/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "knn/oracle_tests.rs"]
mod oracle_tests;

#[cfg(test)]
#[path = "knn/mutant_tests.rs"]
mod mutant_tests;
