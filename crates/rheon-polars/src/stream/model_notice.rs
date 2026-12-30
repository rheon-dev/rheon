//! The one-shot notices a model raises from a step, drained out of line
//! from `run_instance` (moved out of `stream.rs` for its size).

use super::*;

/// Drain any one-shot runtime notice raised by a model step (`dcc`,
/// `half_space_trees`, `krls`), kept out of line from [`run_instance`].
#[cold]
#[inline(never)]
pub(super) fn drain_model_notice(spec: &Spec, model: &mut AnyModel, notified: &mut Notified) {
    match model {
        AnyModel::Dcc(m) => {
            if let Some((j, nu)) = m.take_heavy_tail() {
                notified.raise(heavy_tail::heavy_tail_notice(spec, j, nu));
            }
        }
        AnyModel::HalfSpaceTrees(m) => {
            if let Some(oob) = m.take_limits_notice() {
                notified.raise(hst_limits::hst_limits_notice(spec, &oob));
            }
        }
        AnyModel::Krls(m) => {
            if let Some(drift) = m.take_scale_drift_notice() {
                notified.raise(krls_drift::krls_drift_notice(spec, &drift));
            }
        }
        _ => {}
    }
}

/// Raise the one-shot `kalman` `revert_half_life` underflow notice out of line
/// so its formatting buffer never inflates [`run_instance`]'s stack frame.
#[cold]
#[inline(never)]
pub(super) fn check_kalman_revert_underflow(model: &AnyModel, notified: &mut Notified) {
    if let Some((step_d, rev_hl)) = model.kalman_revert_underflow() {
        notified.revert_underflow.0 = true;
        notified.raise(format!(
            "revert_half_life={rev_hl} underflows 2^(-2*d/r) to 0 at clock step {step_d}, \
             so reverting coefficients forget all state on every step (likely a clock-unit \
             mismatch, such as seconds against nanoseconds). Under explicit q without obs_var \
             this can keep the prior unsized (below_warm_rows). Raise revert_half_life to \
             match the clock's units, or set revert_half_life=float(\"inf\") for a random walk."
        ));
    }
}
