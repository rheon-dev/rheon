//! The horizon on the clock: `horizon_span` and `robust_se_span`.
//!
//! A target that looks ahead `H` of clock leaves two residuals sharing
//! shocks exactly when their rows are under `H` apart on the clock, so the
//! horizon is in the unit of the look-ahead: on a clocked spec a span of
//! the clock, `embargo` unless set, as `horizon_rows` is `embargo` in rows
//! on a spec without a clock. The readers take the Bartlett kernel in time
//! at `B = 2 H` ([`rheon_core::ClockKernel`]): the calibration's Wald test,
//! the CUSUMs and `break_wald`, RESET (exact rings under the group's cap),
//! and Breusch and Pagan's test and `se_coef_hac` (bucket sums, sized by the
//! spec). ARCH LM, White and Spiegelhalter, whose null is independence in
//! the order scored, are refused under one, and Ljung and Box's test is
//! withheld: its skip of the lags inside the overlap has no row form when
//! the overlap is a span. Split from `diagnostics.rs` to keep it under the
//! repository's file-size cap.

use super::Spec;
use crate::span::Span;

/// `(B, B_ns)` of a span: its value in clock units, and its exact
/// nanoseconds where it is a duration.
fn bandwidth_of(s: &Span, times: i128) -> Option<(f64, Option<i128>)> {
    let v = times as f64 * s.value();
    if !(v.is_finite() && v > 0.0) {
        return None;
    }
    let ns = match s {
        Span::Duration(d) => i128::from(d.nanos).checked_mul(times).filter(|&n| n > 0),
        Span::Units(_) => None,
    };
    Some((v, ns))
}

impl Spec {
    /// The target's horizon on the clock, `H`: `horizon_span` where given,
    /// else `embargo`, on a spec with a clock column and no `horizon_rows`;
    /// `None` where it is 0 or there is none.
    pub fn clock_horizon(&self) -> Option<&Span> {
        if self.clock.is_none() || self.horizon_rows.is_some() {
            return None;
        }
        self.horizon_span
            .as_ref()
            .or(self.embargo.as_ref())
            .filter(|s| s.value().is_finite() && s.value() > 0.0)
    }

    /// The kernel's bandwidth `(B, B_ns)` under a horizon on the clock, `B =
    /// 2 H`: on a unit clock lag `l` weighs `1 − l / (2H)`, Newey and West's
    /// weight at `2H − 1` lags, one fewer than the `2h` a horizon of rows
    /// reads, since the triangle in time reaches 0 at `B` itself.
    pub fn clock_bandwidth(&self) -> Option<(f64, Option<i128>)> {
        bandwidth_of(self.clock_horizon()?, 2)
    }

    /// `se_coef_hac`'s bandwidth on the clock: `robust_se_span` where given,
    /// else twice the horizon on the clock unless `robust_se_lags` asks for
    /// lags of rows.
    pub fn robust_se_bandwidth(&self) -> Option<(f64, Option<i128>)> {
        if !self.emit_robust_se || self.clock.is_none() {
            return None;
        }
        if let Some(s) = &self.robust_se_span {
            return bandwidth_of(s, 1);
        }
        if self.robust_se_lags.is_some() {
            return None;
        }
        self.clock_bandwidth()
    }

    /// Whether `se_coef_hac` is written: lags of rows, or a bandwidth on the
    /// clock.
    pub fn robust_se_hac(&self) -> bool {
        self.robust_se_lags_or_default() > 0 || self.robust_se_bandwidth().is_some()
    }

    /// The CUSUMs' and `break_wald`'s bandwidth on the clock.
    pub fn breaks_clock(&self) -> Option<(f64, Option<i128>)> {
        self.emit_breaks.then(|| self.clock_bandwidth()).flatten()
    }

    /// Breusch and Pagan's and RESET's bandwidth on the clock.
    pub fn specification_clock(&self) -> Option<(f64, Option<i128>)> {
        self.emit_specification
            .then(|| self.clock_bandwidth())
            .flatten()
    }

    /// Ljung and Box's test is withheld under a horizon on the clock: the
    /// row lags inside the overlap change with the rows' density, and
    /// leaving out pairs by separation does not make the rest independent.
    pub fn ljung_box_withheld(&self) -> bool {
        self.emit_specification && self.clock_horizon().is_some()
    }

    /// ARCH LM, White's and Spiegelhalter's tests are withheld under a
    /// horizon on the clock, which only a state 2.1.0 saved has beside them
    /// (a new bank refuses it): each reads its residuals as independent, no
    /// long-run form of the three is built, and a look-ahead target's
    /// residuals share the shocks of the rows inside the horizon.
    pub fn independence_withheld(&self) -> bool {
        self.clock_horizon().is_some()
    }

    /// Ljung and Box's lags as the tests are built: none where withheld.
    pub fn ljung_box_lags_kept(&self) -> usize {
        if self.ljung_box_withheld() {
            0
        } else {
            self.ljung_box_lags_or_default()
        }
    }

    /// The diagnostics' exact clock rings in one group beside the
    /// calibration's: one a slot each for the CUSUMs and for RESET.
    pub fn diagnostic_clock_ring_count(&self) -> u64 {
        let per = u64::from(self.breaks_clock().is_some())
            + u64::from(self.specification_clock().is_some());
        per.saturating_mul(self.calibration_clock_slot_count())
    }

    /// Every exact clock ring in one group: the calibration's and the
    /// diagnostics'. Each is held to its share of the cap, or the group's
    /// counter.
    pub fn clock_ring_count(&self) -> u64 {
        let cal = if self.uses_calibration_clock_hac() {
            self.calibration_clock_slot_count()
        } else {
            0
        };
        cal.saturating_add(self.diagnostic_clock_ring_count())
    }

    /// The fixed bytes of every exact clock ring in one group.
    pub fn clock_ring_fixed_bytes(&self) -> u64 {
        let n = self.calibration_clock_slot_count();
        let cal = if self.uses_calibration_clock_hac() {
            n.saturating_mul(self.calibration_clock_fixed_bytes())
        } else {
            0
        };
        let breaks = if self.breaks_clock().is_some() {
            n.saturating_mul(rheon_core::ClockKernel::bytes_for(
                0,
                rheon_core::factor_width(self.quantile_level().is_some()),
                false,
            ))
        } else {
            0
        };
        let reset = if self.specification_clock().is_some() {
            n.saturating_mul(rheon_core::ClockKernel::bytes_for(0, 4, true))
        } else {
            0
        };
        cal.saturating_add(breaks).saturating_add(reset)
    }

    /// What a group's exact clock rings are called in a message.
    pub fn clock_rings_words(&self) -> &'static str {
        if self.diagnostic_clock_ring_count() == 0 {
            "the calibration's clock rings"
        } else {
            "the diagnostics' clock rings"
        }
    }

    /// What a spec on a clock column is told of its horizon, where a reader
    /// is on: Ljung and Box's test withheld under it, and `label_clock`
    /// without `embargo`, which has no look-ahead to default to.
    pub fn clock_horizon_notices(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.clock.is_none() || self.horizon_rows.is_some() {
            return out;
        }
        if self.ljung_box_withheld() {
            out.push(format!(
                "ljung_box is null under a horizon of {} on the clock: Ljung and Box's test \
                 leaves out the lags inside a look-ahead target's overlap, but on a clock the \
                 overlap is a span, and the lags of rows inside it change with how densely \
                 the rows come, while leaving out the pairs closer than the span leaves the \
                 rest still correlated through it. Give horizon_rows where the target looks \
                 ahead a count of rows, or horizon_span=0 where it does not look ahead \
                 (docs/DIAGNOSTICS.md).",
                self.clock_horizon()
                    .map(ToString::to_string)
                    .unwrap_or_default()
            ));
        }
        if self.embargo.is_none()
            && self.horizon_span.is_none()
            && self.label_clock.is_some()
            && !self.horizon_readers().is_empty()
        {
            let names: Vec<&str> = self.horizon_readers().iter().map(|(n, _)| *n).collect();
            out.push(format!(
                "{} read the target's horizon, the span of the clock a look-ahead target's \
                 residuals overlap over, but under label_clock without embargo each row's \
                 label comes at its own time, so there is no one look-ahead to read it from: \
                 the horizon is 0, and a target that looks ahead flags the tests on most \
                 rows. Give horizon_span, the clock a target looks ahead (docs/DIAGNOSTICS.md).",
                names.join(", ")
            ));
        }
        out
    }

    /// Refusals of `horizon_span` and `robust_se_span`.
    pub(super) fn check_horizon_span(&self, no: &mut rheon_core::Refusals) {
        let name = &self.name;
        for (key, given) in [
            ("horizon_span", self.horizon_span.as_ref()),
            ("robust_se_span", self.robust_se_span.as_ref()),
        ] {
            let Some(s) = given else { continue };
            let v = s.value();
            let floor_ok = if key == "horizon_span" {
                v >= 0.0
            } else {
                v > 0.0
            };
            if !(v.is_finite() && floor_ok) {
                no.refuse(format!(
                    "spec {name:?}: {key} must be finite and {}, but it is {s}. Give the \
                     clock a target looks ahead, or leave it out.",
                    if key == "horizon_span" {
                        "at least 0"
                    } else {
                        "above 0"
                    }
                ));
            }
            if self.clock.is_none() {
                no.refuse(format!(
                    "spec {name:?}: {key} is a span of the clock, but the spec has no clock \
                     column. Give horizon_rows, the rows the target looks ahead, or a clock."
                ));
            }
        }
        if self.horizon_span.is_some() && self.horizon_rows.is_some() {
            no.refuse(format!(
                "spec {name:?}: horizon_span and horizon_rows both give the target's horizon, \
                 one on the clock and one in rows. Give horizon_span where the target looks \
                 ahead a span of the clock, or horizon_rows where it looks ahead a count of \
                 rows."
            ));
        }
        if self.horizon_span.is_some() && self.horizon_readers().is_empty() {
            no.refuse(format!(
                "spec {name:?}: horizon_span applies only when emit_calibration, emit_breaks, \
                 emit_specification, emit_robust_se, emit_arch_lm, emit_white or \
                 emit_spiegelhalter is on, but none is. Turn on the diagnostic that should \
                 read it, or leave out horizon_span."
            ));
        }
        if self.robust_se_span.is_some() {
            if !self.emit_robust_se {
                no.refuse(format!(
                    "spec {name:?}: robust_se_span applies only with emit_robust_se=True. \
                     Turn on emit_robust_se, or leave out robust_se_span."
                ));
            }
            if self.robust_se_lags.is_some() {
                no.refuse(format!(
                    "spec {name:?}: robust_se_span and robust_se_lags both give se_coef_hac's \
                     bandwidth, one on the clock and one in rows. Give one of them."
                ));
            }
        }
    }
}
