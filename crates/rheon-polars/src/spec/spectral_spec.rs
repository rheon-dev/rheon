//! The settings of `power_variation`'s terms and of `spectral`, moved out of
//! the spec module unchanged.

use serde::{Deserialize, Serialize};

use super::{ModelClosed, Span, SpanList, WindowBudgetSpec};

/// One term of a `power_variation` spec: its name, which names its fields
/// (`<name>_<target>`), and either `powers` (a multipower term) or `kernel`
/// and `bandwidth` (a kernel-weighted autocovariance sum).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PvSpecTerm {
    pub name: String,
    /// One power a return of the product, oldest first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub powers: Option<Vec<f64>>,
    /// Multiply a multipower term by `n^(Σp/2 − 1) Π μ_p^-1`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub normalize: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<rheon_core::PvKernel>,
    /// `H`, the last lag with weight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bandwidth: Option<usize>,
    /// The flat-top weights `k((h − 1)/H)`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub flat_top: bool,
    /// About the mean of the returns.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub center: bool,
    /// `K`: the term of the `K`-step returns, averaged over the `K`
    /// offsets; absent is 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<usize>,
}

/// `spectral`'s settings beside its periods.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpectralSpec {
    /// The periods to transform at, each a span of the clock (a duration on
    /// a temporal clock); their inverses are the frequencies. One period
    /// may be given alone.
    pub periods: SpanList,
    /// The clock units between rows, `1/fs`; absent is 1.
    #[serde(default)]
    pub spacing: Option<Span>,
    /// `"dft"` (the default) or `"lomb_scargle"`, the generalised Lomb-Scargle
    /// periodogram.
    #[serde(default)]
    pub method: Option<String>,
    /// `"density"` (the default, scipy's) or `"spectrum"`. Applies only under
    /// `method="dft"`.
    #[serde(default)]
    pub scaling: Option<String>,
    /// Remove the weighted mean before the transform; absent is true.
    #[serde(default)]
    pub detrend: Option<bool>,
    /// The bytes a group's state may hold.
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
    /// Clock units of history the transform holds, a hard cutoff: the
    /// sliding-window transform of the rows inside it.
    #[serde(default)]
    pub window_size: Option<Span>,
    /// Which edge holds a row exactly `window_size` old.
    #[serde(default)]
    pub closed: ModelClosed,
    /// Clock units between the window's snapshots.
    #[serde(default)]
    pub snapshot_every: Option<Span>,
    /// At most this many rows between the window's snapshots.
    #[serde(default)]
    pub max_rows_between_snapshots: Option<u32>,
    /// Past this many MiB the group's snapshots thin or refuse.
    #[serde(default)]
    pub window_budget: Option<WindowBudgetSpec>,
}
