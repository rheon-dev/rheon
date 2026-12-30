//! The row loop, [`run_instance`], compiled once with `outlier_threshold`'s
//! lines and once without them.

use super::*;

/// Run one model instance over a run of rows: [`run_instance`], compiled once for
/// an instance with `outlier_threshold` and once for one without, so that the
/// one decision a run is all the option costs a spec that leaves it off.
///
/// Testing a flag at each row instead, the values the option holds across the
/// loop took registers from everything else in it, and every model paid with
/// the option off: up to 45 instructions a row, and one a slot where the copy
/// of the predictions read `n_rows` from the stack again. In the copy without
/// the option its lines fold away. The price is the loop's code twice: about
/// 50 KB more machine code in the extension (arm64).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_model_rows(
    inst: &mut Instance<'_>,
    plans: &[RowPlan],
    features: &FeatureRows,
    targets: &[Vec<f64>],
    released: &[PendingRow],
    min_weight: &[f64],
    reset_on_drift: bool,
    fired: Option<&mut Vec<usize>>,
    front_cuts: &[Option<f64>],
    places: &[(u32, u32)],
    prior_in: Option<PriorView<'_>>,
    capture: Option<(&mut ParentCapture, usize)>,
) -> bool {
    if inst.outliers.is_some() {
        run_instance::<true>(
            inst,
            plans,
            features,
            targets,
            released,
            min_weight,
            reset_on_drift,
            fired,
            front_cuts,
            places,
            prior_in,
            capture,
        )
    } else {
        run_instance::<false>(
            inst,
            plans,
            features,
            targets,
            released,
            min_weight,
            reset_on_drift,
            fired,
            front_cuts,
            places,
            prior_in,
            capture,
        )
    }
}
