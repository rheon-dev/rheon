//! Hierarchical dynamic-prior capture (parent spec) and view (child spec)
//! types for [`Stream`](super::Stream).
//!
//! Kept in its own submodule so `stream.rs` stays well below the repository
//! file-size cap and non-hierarchical streams pay zero extra code in their hot
//! paths.

use super::AnyModel;

/// Per-row dynamic priors in the chunk's row order (`n_rows * width`
/// floats), read by each stream through the rows of its run
/// ([`PriorRows::view`]): one parent's priors serve every child as they
/// are, with no copy in each child's row order (review 2026-12-05, PERF-04).
///
/// - Under `prior_from`, both `pre` (parent coefficients strictly before row
///   `t`) and `post` (parent coefficients after row `t`, for solving `beta(t)`
///   to predict row `t+1`) are populated.
/// - Under a dynamic `coef_prior` column, `pre` is empty (ensuring strict zero
///   lookahead even when an upstream spec's post-row `coef` column is passed
///   directly) and `post` holds the column values.
#[derive(Debug, Clone)]
pub struct PriorRows {
    /// Floats per row: `n_targets * (n_features + fit_intercept)`.
    pub width: usize,
    /// Pre-row parent coefficients (`n * width`, or empty in column mode).
    pub pre: Vec<f64>,
    /// Post-row coefficients (`n * width`, or empty in scoring-only mode).
    pub post: Vec<f64>,
    /// Under a column `coef_prior` and `label_clock`, per row in the
    /// chunk's order: whether a row before it in the bank has a later label
    /// time (review 2026-12-11, GAP-01). Its value is the prior after the
    /// row, and fed from a fit that learns with no delay it holds the
    /// target of every row before it, that one's too, which is not known
    /// when this row is learned: a row learned with a short delay before
    /// an earlier one with a long delay would hand the fit that label
    /// early. Such a row is learned with the prior already in place
    /// ([`PriorView::post_at`] gives none). Empty where no row is.
    pub stale: Vec<bool>,
}

impl PriorRows {
    /// A view of the priors of one run's rows: `rows` are their rows in the
    /// chunk, in the run's order.
    #[inline]
    pub fn view<'a>(&'a self, rows: &'a [usize]) -> PriorView<'a> {
        PriorView {
            width: self.width,
            rows,
            pre: &self.pre,
            post: &self.post,
            stale: &self.stale,
        }
    }
}

/// Borrowed view of [`PriorRows`] for one stream run.
#[derive(Debug, Clone, Copy)]
pub struct PriorView<'a> {
    pub width: usize,
    /// The run's rows in the chunk.
    pub rows: &'a [usize],
    pub pre: &'a [f64],
    pub post: &'a [f64],
    /// [`PriorRows::stale`], by row in the chunk.
    pub stale: &'a [bool],
}

impl<'a> PriorView<'a> {
    /// The run's row `ri`'s floats in `buf`, if available.
    #[inline]
    fn at(&self, buf: &'a [f64], ri: usize) -> Option<&'a [f64]> {
        if buf.is_empty() {
            return None;
        }
        let start = *self.rows.get(ri)? * self.width;
        buf.get(start..start + self.width)
    }

    /// Pre-row slice for run-local row `ri`, if available.
    #[inline]
    pub fn pre_at(&self, ri: usize) -> Option<&'a [f64]> {
        self.at(self.pre, ri)
    }

    /// Post-row slice for run-local row `ri`, if available: none for a
    /// row whose value may hold a label not yet known ([`Self::is_stale`]).
    #[inline]
    pub fn post_at(&self, ri: usize) -> Option<&'a [f64]> {
        if self.is_stale(ri) {
            return None;
        }
        self.at(self.post, ri)
    }

    /// Whether run-local row `ri`'s value is applied nowhere
    /// ([`PriorRows::stale`]).
    #[inline]
    pub fn is_stale(&self, ri: usize) -> bool {
        !self.stale.is_empty()
            && self
                .rows
                .get(ri)
                .is_some_and(|&r| self.stale.get(r).copied().unwrap_or(false))
    }
}

/// Per-run parent coefficient capture buffers, written by `run_instance` when
/// the spec is referenced by a downstream child's `prior_from`.
#[derive(Debug, Default)]
pub struct ParentCapture {
    /// Absolute chunk row indices matching `pre`/`post`.
    pub rows: Vec<usize>,
    /// Floats per row: `n_targets * k_total`.
    pub width: usize,
    /// Pre-row parent coefficients (`rows.len() * width`), `NaN` where unavailable.
    pub pre: Vec<f64>,
    /// Post-row parent coefficients (`rows.len() * width`), `NaN` where unavailable.
    pub post: Vec<f64>,
}

impl ParentCapture {
    pub fn new(width: usize) -> Self {
        Self {
            rows: Vec::new(),
            width,
            pre: Vec::new(),
            post: Vec::new(),
        }
    }

    /// Reserve space for a run of `n_rows` rows initialized to `NaN`, returning
    /// the starting offset (`row_start`) into `self.pre`/`self.post` (in rows).
    pub fn extend_run(&mut self, rows: &[usize]) -> usize {
        let start = self.rows.len();
        self.rows.extend_from_slice(rows);
        let add = rows.len() * self.width;
        self.pre.resize(self.pre.len() + add, f64::NAN);
        self.post.resize(self.post.len() + add, f64::NAN);
        start
    }

    /// Slice for run-local `ri` inside a run that began at `row_start`.
    #[inline]
    pub fn pre_mut(&mut self, row_start: usize, ri: usize) -> &mut [f64] {
        let off = (row_start + ri) * self.width;
        &mut self.pre[off..off + self.width]
    }

    /// Slice for run-local `ri` inside a run that began at `row_start`.
    #[inline]
    pub fn post_mut(&mut self, row_start: usize, ri: usize) -> &mut [f64] {
        let off = (row_start + ri) * self.width;
        &mut self.post[off..off + self.width]
    }
}

/// Write a parent model's ready coefficients into `dst` (`m * k_total`),
/// leaving any unready, warming, or non-finite target slice as `NaN`.
///
/// Ready is what the parent would itself serve a row by, target by target:
/// `min_settled`, the target's `min_weight` floor, and the noise gate at the
/// parent's own `max_error_inflation` (`max_infl`; infinite is off). The gate
/// is read with no row ([`AnyModel::handover_inflation_into`]). Without it a
/// child was shrunk toward coefficients the parent withheld as mostly
/// estimation error, and served from them (PLAN 888).
///
/// For a 3-level hierarchy (`global -> sector -> ticker`), if an intermediate
/// `ewridge` parent is itself at cold start (`w_j == 0`) with `min_weight == 0`
/// and holds a valid finite upstream `prior_pre` for target `j`, it forwards
/// its cold-start prior so the grandchild inherits it causally on row 0 too.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_ready_coefs(
    model: &AnyModel,
    m: usize,
    k_total: usize,
    min_weight: &[f64],
    min_settled: f64,
    settled: f64,
    max_infl: f64,
    upstream_pre: Option<&[f64]>,
    tn_buf: &mut Vec<f64>,
    dst: &mut [f64],
) {
    dst.fill(f64::NAN);
    debug_assert_eq!(dst.len(), m * k_total);
    if min_settled > 0.0 && settled.is_finite() && settled < min_settled {
        return;
    }
    let solved = model.solved_copy();
    let model = solved.as_ref().unwrap_or(model);
    let own_weights = model.target_n_eff_into(tn_buf);
    let shared_w = model.n_eff();
    // The default floor reads each target's Kish size, where the model's
    // floor does ([`AnyModel::min_weight_kish`]), into a vector this thread
    // keeps, so a parent's row allocates none.
    let mut kish = KISH.take();
    let reads_kish = model.target_kish_into(&mut kish);
    // The noise gate, read once a target has passed its floor: below it the
    // verdict reaches nothing, and the read can cost a solve's shares.
    let mut infl = INFL.take();
    let mut gated: Option<bool> = None;
    for j in 0..m {
        let w_j = if own_weights {
            tn_buf.get(j).copied().unwrap_or(shared_w)
        } else {
            shared_w
        };
        let floor_j = min_weight.get(j).copied().unwrap_or(0.0);
        let short = if reads_kish {
            !rheon_core::kish_meets(kish.get(j).copied().unwrap_or(0.0), floor_j)
        } else {
            w_j < floor_j
        };
        if short {
            continue;
        }
        // At or above the limit, as the parent's own rows are withheld.
        if max_infl.is_finite()
            && *gated.get_or_insert_with(|| {
                model.handover_inflation_into(upstream_pre, &mut infl, max_infl)
            })
            && infl.get(j).is_some_and(|&r| r >= max_infl)
            // A bounded fit 2.2.0 solved under a parent's prior is served
            // until its next solve records what the gate reads, and so is
            // handed down until then.
            && !(upstream_pre.is_some() && model.unjudged_slots().contains(&j))
        {
            continue;
        }
        let target_dst = &mut dst[j * k_total..(j + 1) * k_total];
        if w_j > 0.0 {
            // Read in place (`coefficient_row_into`): two of these a parent
            // row cloned the whole fit twice (review 2026-12-05, PERF-04).
            if !model.coefficient_row_into(j, target_dst)
                || !target_dst.iter().all(|v| v.is_finite())
            {
                target_dst.fill(f64::NAN);
            }
        } else if let Some(up) = upstream_pre
            && let Some(slot) = up.get(j * k_total..(j + 1) * k_total)
            && slot.iter().all(|v| v.is_finite())
            && let AnyModel::EwRidge(ew) = model
            && ew.cfg().prior_weight.is_some()
            && (!ew.cfg().fit_intercept || ew.cfg().prior_include_intercept)
        {
            // Forward cold-start prior through a multi-level hierarchy.
            target_dst.copy_from_slice(slot);
        }
    }
    KISH.set(kish);
    INFL.set(infl);
}

thread_local! {
    /// [`write_ready_coefs`]' targets' Kish sizes, kept across its calls.
    static KISH: std::cell::Cell<Vec<f64>> = const { std::cell::Cell::new(Vec::new()) };
    /// Its targets' noise-gate ratios, likewise.
    static INFL: std::cell::Cell<Vec<f64>> = const { std::cell::Cell::new(Vec::new()) };
}
