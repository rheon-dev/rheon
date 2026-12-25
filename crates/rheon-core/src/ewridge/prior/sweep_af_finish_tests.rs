//! What a bounded solve under a prior makes of the solver's status. A solve
//! that stops at the solver's iteration limit keeps the point it reached and
//! is counted as a failure.

use super::{finish_centred_qp, finish_origin_qp};
use crate::qp::QpStatus;

#[test]
fn a_solve_stopped_at_the_iteration_limit_is_counted() {
    let prev = [9.0, 9.0, 9.0];
    for (status, counted) in [(QpStatus::Converged, 0), (QpStatus::MaxIter, 1)] {
        // Slopes (2, 3) at means (1, 2) and `ybar = 10`: the intercept is
        // `10 - 8 = 2`.
        let mut beta = [f64::NAN, 2.0, 3.0];
        let mut failures = 4;
        finish_centred_qp(
            status,
            Some(&prev),
            &mut beta,
            &[1.0, 2.0],
            10.0,
            5.0,
            1.0,
            0.0,
            false,
            &mut failures,
        );
        assert_eq!(
            (beta, failures),
            ([2.0, 2.0, 3.0], 4 + counted),
            "{status:?}"
        );

        let mut beta = [2.0, 3.0];
        let mut failures = 4;
        finish_origin_qp(status, Some(&prev[..2]), &mut beta, &mut failures);
        assert_eq!((beta, failures), ([2.0, 3.0], 4 + counted), "{status:?}");
    }
}
