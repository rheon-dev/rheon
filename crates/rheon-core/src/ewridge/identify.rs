//! The identification rule (PLAN 538 Q6): `ewridge` serves a row whose
//! prediction is an estimable function of the rows its fit holds, and
//! withholds one that is not, judged by the row's own leverage.
//!
//! In a design that leaves a direction `v` open, `x'β` is estimable exactly
//! when the row, centred as the fit centres it, lies in the rows' span:
//! every solution of the normal equations then gives it the same value
//! (Searle, *Linear Models*, ch. 5). Off the span the prediction carries
//! `x_⊥ β_v`, and `β_v` is the ridge's. The row's leverage over Kish's size,
//!
//! ```text
//! h(x) = (1 + z' (C + ρI)⁻¹ z) / n_kish,   z = D⁻¹ (x − m)
//! ```
//!
//! (the `1` the mean's own, `C` the normalised centred Gram, `D` its
//! scales), holds `x_⊥² / (ρ n_kish)`: about `10⁶ x_⊥²` at the default
//! ridge, where the rung a singular system is raised to, a share of each
//! column's own diagonal, stands in for `ρ` at `ridge = 0`. So the
//! row is withheld where `sqrt(1 + h(x))` reaches the limit, the estimation
//! variance at least the noise's at the default `√2`: one statistic for the
//! numerical ridge, a ridge the user chose (where a moderate `x_⊥` is judged
//! like any other leverage) and none, with no count of rows or weight. A
//! column the standardiser dropped as constant is a direction no ridge
//! reaches: a row off its value has `h = ∞`.
//!
//! **The screen.** The exact form is a solve against the kept factor, `k²`
//! a slot. `z' A⁻¹ z ≤ |z|² λ_max(A⁻¹) ≤ |z|² tr(A⁻¹)`, and `tr(A⁻¹)` is
//! read once a solve (the inverse's diagonal, which `coef_variance` caches
//! too), so a row whose bound is already below the limit is decided in
//! `O(k)`; only a row the bound cannot clear is read exactly. The two
//! decide alike: the bound is widened past the rounding of both reads.

use super::*;

/// How far the screen's bound is widened, so that the rounding of the trace
/// and of the exact form can never put the bound under the form it bounds.
const SCREEN_MARGIN: f64 = 1.0 + 1e-9;

impl EwRidge {
    /// Turn the identification rule on at `limit`, or off (`None`): with
    /// it, a row whose `sqrt(1 + h(x))` reaches `limit` is withheld as
    /// `not_identified`, teaches `sigma` nothing, and the model's own floor
    /// is no weight. It reads each solve's system, so it keeps them
    /// ([`Self::set_keep_factor`]). Configuration that travels with the
    /// state.
    pub fn set_identify_limit(&mut self, limit: Option<f64>) {
        self.identify_limit = limit;
        if limit.is_some_and(f64::is_finite) {
            self.keep_factor = true;
        }
    }

    /// The noise gate's ratio per slot with the row's own folded in where
    /// the identification rule is on: `out` holds the average's
    /// ([`Self::inflation_into`]), and each slot below `limit` takes the
    /// row's `sqrt(1 + h(x))` where that is larger, so the gate withholds a
    /// row the average passes but its own leverage does not. Out of line:
    /// the rule is on under a `window_size` alone, and a fit without one
    /// pays only the caller's test of `identify_limit`, where the call made
    /// and returning at once cost the bank's `ewridge` at 5 features about
    /// 24 instructions a row (arm64).
    #[inline(never)]
    pub(super) fn fold_row_gate(&self, x: &[f64], out: &mut [f64], limit: f64) {
        if self.identify_limit.is_none() || !limit.is_finite() {
            return;
        }
        crate::scratch::lend(&IDENTIFY_BUF, |Ratios(ratio)| {
            if !self.row_identification_into(x, ratio, limit) {
                return;
            }
            for (o, &r) in out.iter_mut().zip(ratio.iter()) {
                if *o < limit
                    && !matches!(
                        r.partial_cmp(o),
                        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                    )
                {
                    *o = r;
                }
            }
        });
    }

    /// Take the identification rule from `fresh`, the model the spec builds
    /// today, where this one -- loaded from a state saved before the rule --
    /// carries none (PLAN 538 Q6; a tier (c) change of definition). The
    /// fit, its sums and its served coefficients continue as they are; the
    /// model's own floor of a weight per coefficient gives way to the rule,
    /// where the spec left `min_weight` to its default, and the systems are
    /// kept from the next solve, from which rows are judged.
    pub fn adopt_identification(&mut self, fresh: &Self) {
        let Some(limit) = fresh.identify_limit else {
            return;
        };
        if self.identify_limit.is_some() || self.cfg.constraint.is_some() {
            return;
        }
        if !self.min_weight_output_only && !fresh.min_weight_output_only {
            std::sync::Arc::make_mut(&mut self.cfg).min_weight = fresh.cfg.min_weight;
        }
        self.keep_factor = true;
        self.identify_limit = Some(limit);
    }

    /// The identification rule's limit ([`Self::set_identify_limit`]).
    pub fn identify_limit(&self) -> Option<f64> {
        self.identify_limit
    }

    /// Per slot, `sqrt(1 + h(x))` as the identification rule reads it:
    /// exact wherever it could reach `limit` (`f64::NEG_INFINITY` for every
    /// value exact), and below `limit` some value below it. Infinite before
    /// the first solve and where a slot has no weight; NaN where the fit is
    /// withheld as ill-conditioned. `false` where the model reads none: a
    /// bounded fit, whose system keeps no unconstrained inverse.
    pub fn row_identification_into(&self, x: &[f64], out: &mut Vec<f64>, limit: f64) -> bool {
        self.row_identification_at(x, out, limit, self.cfg.min_weight)
    }

    /// [`Self::row_identification_into`] of a read at the weight `floor`
    /// ([`OnlineModel::predict_with_floor`]): infinite below it.
    fn row_identification_at(&self, x: &[f64], out: &mut Vec<f64>, limit: f64, floor: f64) -> bool {
        if self.cfg.constraint.is_some() {
            out.clear();
            return false;
        }
        let (m, nc) = (self.cfg.n_targets, self.cfg.n_combos());
        out.clear();
        out.resize(m * nc, f64::INFINITY);
        // A fit solved before the rule was on (a state saved by an earlier
        // version, `adopt_identification`) kept no system to read: the rule
        // judges from its next solve on, and serves as before until then.
        if self.beta.is_some() && self.ready.systems.is_empty() {
            out.clear();
            return false;
        }
        if self.beta.is_none() || self.ready.system_of.len() != m * nc {
            return true;
        }
        crate::scratch::lend(&INFLUENCE_BUFS, |b| {
            // The weight the floor reads, the window's where there is one,
            // into a kept list (`window_weights` formed one a row).
            if floor > 0.0 {
                let windowed = self.win.as_ref().and_then(|win| {
                    let (f, old) = win.snaps.cut(win.clock, self.cfg.decay, 0)?;
                    self.acc.window_weights_onto(&old.acc, f, &mut b.wj)
                });
                if windowed.unwrap_or(self.acc.cross.w) < floor {
                    return;
                }
            }
            self.row_inflation_slots(x, m, nc, out, b, limit);
        });
        true
    }

    /// Withhold, as `not_identified`, each slot of `out`'s prediction that
    /// the identification rule does not serve: read after the prediction,
    /// at its `floor`, before the row is learned. Out of line, as [`Self::fold_row_gate`]
    /// is, and reached only behind the test of `identify_limit`.
    #[inline(never)]
    pub(super) fn withhold_unidentified(&self, x: &[f64], limit: f64, floor: f64, out: &mut Step) {
        crate::scratch::lend(&IDENTIFY_BUF, |Ratios(ratio)| {
            if !self.row_identification_at(x, ratio, limit, floor) {
                return;
            }
            let mut any = false;
            for (p, r) in out.pred.iter_mut().zip(ratio.iter()) {
                // NaN, an ill-conditioned slot, is the fit's own reason.
                if p.is_finite() && *r >= limit {
                    *p = f64::NAN;
                    any = true;
                }
            }
            if any {
                out.withhold(crate::Reason::NotIdentified);
            }
        });
    }

    /// `h(x)`'s form against a kept system: the exact `z' A⁻¹ z`, scaled to
    /// the mean-form Gram's units, or, where the screen already clears the
    /// row, its bound. `n` is Kish's size and `int_term` the intercept's
    /// share; `limit` as [`Self::row_identification_into`] takes it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn identify_form(
        sys: &System,
        factor: &SpdFactor,
        proj: Option<&ConstraintProj>,
        v: &[f64],
        work: &mut QuadWork,
        fw: &mut Vec<f64>,
        n: f64,
        int_term: f64,
        limit: f64,
    ) -> f64 {
        if !limit.is_finite() {
            let form = match proj {
                Some(p) => p.projected_quad_spd(factor, v),
                None => factor.quad_form(v, work),
            };
            return form * sys.scale;
        }
        if let Some(p) = proj {
            return p.projected_quad_spd(factor, v) * sys.scale;
        }
        let trace = *sys.trace.0.get_or_init(|| factor.inverse_trace(fw));
        let vv: f64 = v.iter().map(|a| a * a).sum();
        let bound = vv * trace * sys.scale * SCREEN_MARGIN;
        if bound.is_finite() && (1.0 + (bound + int_term) / n).sqrt() < limit {
            return bound;
        }
        factor.forward_norm2(v, fw) * sys.scale
    }

    /// Whether `x` is off a column the standardiser dropped from `sys` as
    /// constant: a direction its fit leaves open whatever the ridge.
    pub(super) fn off_flat(&self, sys: &System, x: &[f64]) -> bool {
        sys.flat.iter().any(|&(zi, held)| self.z_at(x, zi) != held)
    }
}

/// The per-slot ratios, a type of their own so the scratch lender's box
/// holds a struct rather than a bare `Vec`.
#[derive(Default)]
struct Ratios(Vec<f64>);

thread_local! {
    /// The per-slot ratios [`EwRidge::withhold_unidentified`] reads, lent
    /// to each row's read.
    static IDENTIFY_BUF: std::cell::Cell<Option<Box<Ratios>>> =
        const { std::cell::Cell::new(None) };
}
