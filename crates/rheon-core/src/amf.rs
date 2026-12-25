//! Aggregated Mondrian Forest (`AmfClassifier` and `AmfRegressor`,
//! Lakshminarayanan, Roy and Teh 2014; Mourtada, Gaïffas and Scornet 2021):
//! online Mondrian trees with exact Bayesian averaging over all tree prunings
//! via Context Tree Weighting (CTW), deterministic Philox split-time and cut
//! draws (`LANE_AMF_CUT`), and an exact closed-form node cap derived from
//! `max_state_bytes`.
//!
//! ## Algorithm overview
//!
//! Each tree maintains a recursive Mondrian partition whose nodes hold exact
//! feature bounding boxes `[l_j, u_j]`, Dirichlet-smoothed class counts
//! `(n_c + alpha) / (W + alpha * C)` (classification) or running weighted
//! means (regression), cumulative negative weighted loss `log_weight`, and
//! CTW subtree log-weight `log_weight_tree`.
//!
//! When row `x` arrives at node `v` with bounding-box extension
//! `eta(x) = sum_j (max(0, x_j - u_j) + max(0, l_j - x_j)) > 0`, a split time
//! increment `E ~ Exp(eta(x))` is drawn from Philox `LANE_AMF_CUT`. If
//! `tau_v + E` precedes `v`'s existing split time (always true at a non-pure
//! leaf within the node budget), a new split is inserted above `v` along a
//! feature chosen proportionally to its extension with a threshold drawn
//! uniformly inside the extension gap.
//!
//! Context Tree Weighting updates `log_weight_tree` bottom-up along the
//! traversed path:
//! ```text
//! log_weight_tree(v) = log_weight(v)                                           (leaf)
//! log_weight_tree(v) = ln(0.5 * exp(log_weight(v))
//!                         + 0.5 * exp(log_weight_tree(L) + log_weight_tree(R))) (branch)
//! ```
//! Prediction performs a single allocation-free top-down pass using the exact
//! stopping weights `alpha_v = 0.5 * exp(log_weight(v) - log_weight_tree(v))`,
//! averaging over all prunings of every tree in closed form.
//!
//! **Feature scaling.** Because the split rate `eta(x)` sums raw coordinate
//! extensions across features, feature scales directly govern split frequency;
//! pair with standardized or `[0, 1]`-scaled inputs when features differ by
//! orders of magnitude.
//!
//! **Portability.** Context Tree Weighting log-weight updates and stopping
//! probabilities (`exp`, `log1p`) accumulate recursively across rows and use
//! pure-Rust `libm` so tree weights, probabilities, predictions, and saved
//! states are bit-identical across macOS, Linux, and Windows.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::clock_span::check_max_state_bytes;
use crate::model::check_min_weight;
use crate::philox::LaneReader;

#[cfg(test)]
mod cap_tests;
pub mod classifier;
pub mod regressor;

pub use classifier::{AmfClassifier, AmfClassifierCfg, amf_clf_node_bytes, amf_clf_tree_bytes};
pub use regressor::{
    AmfRegressor, AmfRegressorCfg, AmfStepScale, amf_reg_node_bytes, amf_reg_tree_bytes,
};

/// A forest's `max_state_bytes` where a spec sets none: 64 MiB a group.
///
/// Larger than every other model's [`crate::DEFAULT_STATE_BYTES`] (256 KiB)
/// because a forest's accuracy on a long stream is set by how deep its trees
/// may grow, and each distinct row outside a leaf's box adds two nodes to a
/// tree: at 256 KiB, ten trees of two features stop cutting after about 136
/// rows. 64 MiB is the smallest power of two at which ten trees' tail error
/// came within seed noise of river's unbounded `AMFRegressor` and
/// `AMFClassifier` on every stream measured whose forest reached its cap, up
/// to 200,000 rows of 10 features; at 32 MiB the 10-feature classifier ended 4.7% above river's
/// log-loss at 200,000 rows. It is a default, not a limit: a larger cap may
/// be written, up to the run's `max_total_bytes`. Nor is it an allocation: a
/// forest holds only the nodes its rows have cut, so a group of few rows
/// holds few bytes, and a bank of `G` groups that each reach it holds `G`
/// times it.
// PLAN 694; the user, 2026-12-12: "Raise the amf default to match river".
// The measurement: CHANGELOG, Unreleased, Changed, and
// docs/records/TREES-AND-ENSEMBLES-DESIGN.md §8.7.
pub const AMF_DEFAULT_STATE_BYTES: u64 = 64 << 20;

/// Packed forest-level header bytes (`w_sum`, `labeled_weight`/`rows_learned`,
/// plus settings metadata).
pub(crate) const AMF_FOREST_HEADER_BYTES: u64 = 64;

/// Packed per-tree fixed header bytes (`nodes` vector header and metadata).
pub(crate) const AMF_TREE_HEADER_BYTES: u64 = 16;

/// Packed fixed per-node bytes shared by classifier and regressor nodes
/// (`parent`, `left`, `right`, `feature` = 16 B; `time`, `threshold`, `w_sum`,
/// `log_weight`, `log_weight_tree` = 40 B; `is_leaf` packed into node header).
pub(crate) const AMF_NODE_FIXED_BYTES: u64 = 56;

/// Sentinel index for a missing parent (root) or missing child (leaf).
pub(crate) const NO_NODE: u32 = u32::MAX;

/// Safety floor for cumulative `log_weight` so extreme losses never overflow to
/// `-inf` and break `log_avg_exp` subtraction.
pub(crate) const LOG_WEIGHT_FLOOR: f64 = -1e290;

/// Transient cap notice raised when a tree first hits the byte budget and not
/// yet taken by the caller. Never serialized and excluded from equality checks
/// so save/restore round-trips agree whether or not the notice was drained.
#[derive(Debug, Clone, Default)]
pub(crate) struct CapNotice(pub(crate) Option<u64>);

impl PartialEq for CapNotice {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Min-heap key for time-ordered Mondrian tree pruning: expands the retained
/// internal branch whose children carry the earliest split `time` first.
#[derive(Clone, Copy)]
struct SplitKey {
    time: f64,
    idx: usize,
}

impl PartialEq for SplitKey {
    fn eq(&self, other: &Self) -> bool {
        self.time.to_bits() == other.time.to_bits() && self.idx == other.idx
    }
}

impl Eq for SplitKey {}

impl Ord for SplitKey {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .time
            .total_cmp(&self.time)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

impl PartialOrd for SplitKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Select up to `target` (`>= 1`) nodes to retain when pruning a Mondrian tree
/// by split time.
///
/// Always retains the root (`0`) and repeatedly expands the retained internal
/// branch whose children carry the earliest `time`, producing a rooted full
/// binary subtree closed under parents in topological (parent-before-child)
/// order so a reverse pass recomputes exact CTW `log_weight_tree` values.
///
/// `children_of(u)` returns `Some((left, right, split_time))` when node `u` is
/// an internal branch, or `None` when `u` is a leaf.
pub(crate) fn time_prune_order(
    n_nodes: usize,
    target: usize,
    mut children_of: impl FnMut(usize) -> Option<(usize, usize, f64)>,
) -> (Vec<usize>, Vec<u32>) {
    let mut new_idx = vec![NO_NODE; n_nodes];
    let mut order = Vec::with_capacity(target.min(n_nodes));
    let mut heap = BinaryHeap::new();

    new_idx[0] = 0;
    order.push(0usize);
    if let Some((_, _, split_time)) = children_of(0) {
        heap.push(SplitKey {
            time: split_time,
            idx: 0,
        });
    }

    while order.len() + 2 <= target {
        let Some(SplitKey { idx: u, .. }) = heap.pop() else {
            break;
        };
        let Some((l, r, _)) = children_of(u) else {
            continue;
        };
        new_idx[l] = order.len() as u32;
        order.push(l);
        if let Some((_, _, tl)) = children_of(l) {
            heap.push(SplitKey { time: tl, idx: l });
        }
        new_idx[r] = order.len() as u32;
        order.push(r);
        if let Some((_, _, tr)) = children_of(r) {
            heap.push(SplitKey { time: tr, idx: r });
        }
    }

    (order, new_idx)
}

/// Numerically stable `ln(0.5 * exp(a) + 0.5 * exp(b))` via pure-Rust `libm`.
///
/// Reduces to exact `0.0` when `a == b == 0.0` and never overflows or emits
/// `NaN` for finite inputs.
#[inline]
pub(crate) fn log_avg_exp(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if !hi.is_finite() {
        return hi;
    }
    if !lo.is_finite() {
        return (hi - std::f64::consts::LN_2).max(LOG_WEIGHT_FLOOR);
    }
    let diff = lo - hi;
    let raw = if diff < -745.0 {
        hi - std::f64::consts::LN_2
    } else {
        hi + libm::log1p(libm::exp(diff)) - std::f64::consts::LN_2
    };
    raw.max(LOG_WEIGHT_FLOOR)
}

/// Exact CTW stopping probability `0.5 * exp(log_weight - log_weight_tree)` in
/// `[0, 1]` for an internal branch during top-down prediction.
#[inline]
pub(crate) fn ctw_stop_prob(log_weight: f64, log_weight_tree: f64) -> f64 {
    let arg = (log_weight - std::f64::consts::LN_2) - log_weight_tree;
    if !arg.is_finite() {
        return if arg.is_sign_negative() { 0.0 } else { 1.0 };
    }
    if arg >= 0.0 {
        1.0
    } else if arg < -745.0 {
        0.0
    } else {
        libm::exp(arg).clamp(0.0, 1.0)
    }
}

/// Total L1 extension of a point `x` outside bounding box `[box_min, box_max]`.
#[inline]
pub(crate) fn range_extension(box_min: &[f64], box_max: &[f64], x: &[f64]) -> f64 {
    let mut eta = 0.0;
    for ((&lo, &hi), &xj) in box_min.iter().zip(box_max).zip(x) {
        if xj > hi {
            eta += xj - hi;
        } else if xj < lo {
            eta += lo - xj;
        }
    }
    eta
}

/// Expand bounding box `[box_min, box_max]` to enclose `x`.
#[inline]
pub(crate) fn extend_box(box_min: &mut [f64], box_max: &mut [f64], x: &[f64], empty: bool) {
    if empty {
        box_min.copy_from_slice(x);
        box_max.copy_from_slice(x);
    } else {
        for ((lo, hi), &xj) in box_min.iter_mut().zip(box_max.iter_mut()).zip(x) {
            if xj < *lo {
                *lo = xj;
            }
            if xj > *hi {
                *hi = xj;
            }
        }
    }
}

/// Sample a split feature proportional to its bounding-box extension and a
/// uniform threshold inside the extension gap. Returns `(feature, threshold,
/// is_right_extension)`.
pub(crate) fn sample_cut_feature(
    box_min: &[f64],
    box_max: &[f64],
    x: &[f64],
    eta: f64,
    reader: &mut LaneReader,
) -> Option<(usize, f64, bool)> {
    let target = reader.next_u01() * eta;
    let mut cum = 0.0;
    let mut chosen: Option<(usize, bool)> = None;
    for (j, ((&lo, &hi), &xj)) in box_min.iter().zip(box_max).zip(x).enumerate() {
        let (ext, is_right) = if xj > hi {
            (xj - hi, true)
        } else if xj < lo {
            (lo - xj, false)
        } else {
            continue;
        };
        chosen = Some((j, is_right));
        cum += ext;
        if cum >= target {
            break;
        }
    }
    let (f, is_right) = chosen?;
    let u = reader.next_u01();
    let (lo, hi) = if is_right {
        (box_max[f], x[f])
    } else {
        (x[f], box_min[f])
    };
    let diff = hi - lo;
    let thr = if diff.is_finite() {
        (lo + u * diff).clamp(lo, hi)
    } else {
        (lo * (1.0 - u) + hi * u).clamp(lo, hi)
    };
    thr.is_finite().then_some((f, thr, is_right))
}

/// Validate settings shared between [`AmfClassifierCfg`] and
/// [`AmfRegressorCfg`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_amf_common(
    k_name: &str,
    n_features: usize,
    n_estimators: usize,
    step: f64,
    max_nodes: Option<usize>,
    min_weight: f64,
    max_state_bytes: Option<u64>,
    min_state_bytes: u64,
    cap: u64,
    no: &mut crate::Refusals,
) {
    if n_features == 0 {
        no.refuse(format!(
            "{k_name}: the model needs at least one feature, but it has none. Name at least one \
             column in features."
        ));
    }
    if n_estimators == 0 {
        no.refuse(format!(
            "{k_name}: n_estimators must be at least 1, but it is 0. Set n_estimators to the \
             number of trees in the forest, such as 10."
        ));
    }
    if !(step.is_finite() && step > 0.0) {
        no.refuse(format!(
            "{k_name}: step must be finite and above 0, but it is {step}. Set step to a positive \
             aggregation step size, such as 1.0."
        ));
    }
    if let Some(m) = max_nodes
        && m == 0
    {
        no.refuse(format!(
            "{k_name}: max_nodes must be at least 1, but it is 0. Set max_nodes to a positive \
             node limit or leave it unset."
        ));
    }
    no.take(check_min_weight(k_name, min_weight));
    no.take(check_max_state_bytes(k_name, max_state_bytes));
    if n_features > 0 && n_estimators > 0 && min_state_bytes > cap {
        no.refuse(format!(
            "{k_name}: {cap_w0} is below the {min_state_bytes} bytes one root node a tree needs. \
             {raise_w}, or reduce n_estimators.",
            cap_w0 = crate::cap_words::cap_paren(cap),
            raise_w = crate::cap_words::raise_at_least(min_state_bytes),
        ));
    }
}

#[cfg(test)]
mod mutant_tests;
