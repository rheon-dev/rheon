//! `hac_kernel`: the window the long-run variances read under a declared
//! horizon ([`rheon_core::HacKernel`], whose module docs give the trade
//! and its measurement).
//!
//! Under a horizon the target declares -- `horizon_rows`, `embargo` read as
//! rows, or a horizon on the clock -- the scores overlap by construction up
//! to the horizon and not past it. The truncated window, the default, reads
//! every lag inside it at its whole weight and none past it, with
//! Bartlett's window at twice the horizon kept beside it as a floor;
//! `"bartlett"` reads Bartlett's alone, as 2.1.0 did, and `"trapezoid"` a
//! window flat to the horizon and falling to 0 at twice it. A bandwidth
//! the spec writes itself (`robust_se_lags`, `robust_se_span`) declares no
//! overlap, and stays Bartlett's.

use rheon_core::{HacKernel, LagKernel};

use super::Spec;
use super::pinned::Era;

impl Spec {
    /// Whether a long-run variance reads a declared horizon: one of the
    /// calibration, the breaks, the specification tests or `se_coef_hac`
    /// is on, under a horizon of rows or on the clock.
    pub fn hac_kernel_applies(&self) -> bool {
        let on = self.emit_calibration
            || self.emit_breaks
            || self.emit_specification
            || self.emit_robust_se;
        on && (self.horizon() > 0 || self.clock_horizon().is_some())
    }

    /// The window: the spec's, else its pin, else the code's (truncated).
    pub fn hac_kernel_or_default(&self) -> HacKernel {
        self.hac_kernel
            .clone()
            .or_else(|| self.pins().and_then(|p| p.hac_kernel.clone()))
            .or_else(|| self.d_hac_kernel(Era::Current))
            .and_then(|s| HacKernel::from_name(&s))
            .unwrap_or_default()
    }

    /// The window the horizon's readers take beside Bartlett's, `None` for
    /// Bartlett's alone or without a horizon. Of rows it stops below the
    /// horizon in rows; on the clock, below half the bandwidth.
    pub fn hac_window(&self) -> Option<LagKernel> {
        if !self.hac_kernel_applies() {
            return None;
        }
        let kernel = self.hac_kernel_or_default();
        (kernel != HacKernel::Bartlett).then(|| LagKernel {
            kernel,
            horizon: if self.clock_horizon().is_some() {
                0
            } else {
                self.horizon()
            },
        })
    }

    /// `se_coef_hac`'s window: the horizon's, where its lags or bandwidth
    /// are the horizon's own; Bartlett's where the spec writes them.
    pub fn robust_se_window(&self) -> Option<LagKernel> {
        if self.robust_se_lags.is_some() || self.robust_se_span.is_some() {
            return None;
        }
        self.hac_window()
    }

    pub(super) fn ex_hac_kernel(&self) -> Option<String> {
        self.hac_kernel.clone()
    }

    pub(super) fn put_hac_kernel(&mut self, v: String) {
        self.hac_kernel = Some(v);
    }

    /// The truncated window now; 2.1.0 read Bartlett's.
    pub(super) fn d_hac_kernel(&self, era: Era) -> Option<String> {
        self.hac_kernel_applies().then(|| {
            match era {
                Era::Current => "truncated",
                Era::Released => "bartlett",
            }
            .into()
        })
    }

    /// Refusals of `hac_kernel`.
    pub(super) fn check_hac_kernel(&self, no: &mut rheon_core::Refusals) {
        let Some(k) = &self.hac_kernel else { return };
        let name = &self.name;
        if HacKernel::from_name(k).is_none() {
            no.refuse(format!(
                "spec {name:?}: hac_kernel must be one of {}, but it is {k:?}. Give \
                 \"truncated\" for every lag inside the horizon at its whole weight, \
                 \"bartlett\" for Newey and West's triangle, or leave it out.",
                HacKernel::NAMES
                    .iter()
                    .map(|n| format!("{n:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if !self.hac_kernel_applies() {
            no.refuse(format!(
                "spec {name:?}: hac_kernel sets the window a long-run variance reads under \
                 the target's horizon, but no horizon is read here: it applies under \
                 horizon_rows, an embargo or a horizon_span, with emit_calibration, \
                 emit_breaks, emit_specification or emit_robust_se on. Give the horizon, \
                 turn on the diagnostic that should read it, or leave out hac_kernel."
            ));
        }
    }
}
