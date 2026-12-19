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
