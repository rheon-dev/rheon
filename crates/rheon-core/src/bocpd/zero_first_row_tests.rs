//! A row of no weight that opens a stream on a given prior is scored like any
//! other row: its share of the stream's mean weight is the whole of it, since
//! the stream has no mean yet and `0 / 0` is not a share.

use super::tests::cfg;
use super::*;
use crate::OnlineModel;

/// The first row's outputs are read before it is learned, so they do not
/// depend on its weight, and a zero-weight one teaches nothing.
#[test]
fn a_zero_weight_first_row_is_scored_as_a_weighted_one_is() {
    for emission in [BocpdEmission::Diag, BocpdEmission::Gaussian] {
        let new = || {
            Bocpd::new(BocpdCfg {
                emission,
                prior_nu: Some(3.0),
                ..cfg(1)
            })
            .unwrap()
        };
        let (mut zero, mut one) = (new(), new());
        let got = zero.step(&[0.5], &[], 1.0, 0.0);
        let want = one.step(&[0.5], &[], 1.0, 1.0);
        assert!(
            want.pred.iter().all(|v| v.is_finite()),
            "{emission:?}: {:?}",
            want.pred
        );
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got.pred), bits(&want.pred), "{emission:?}");
        assert_eq!(zero.solve_failures, 0, "{emission:?}");
        assert_eq!(zero.n_eff(), 0.0, "{emission:?}");
    }
}
