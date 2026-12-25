//! The buffer that keeps signed residuals keeps them from its first row.

use super::*;

/// A buffer made for the centred MAD holds each learned row's residual with
/// its sign, a row whose residual is not a number as `SIGNED_NOT_TAKEN`, and
/// so reports a scale from them, whether made alone or one per target.
#[test]
fn a_signed_buffer_holds_each_residual_with_its_sign() {
    let per_target = RefitBuf::per_target_signed(100, 2, true, true);
    assert_eq!(per_target.len(), 2);
    for mut b in per_target
        .into_iter()
        .chain([RefitBuf::keeping_signed_resid()])
    {
        assert!(b.is_signed());
        for (i, e) in [-2.5, 4.0, f64::NAN, -1.0].into_iter().enumerate() {
            b.learn_scored(&[i as f64], 0.0, e, 1.0, 1.0, 1.0, 100);
        }
        assert_eq!(
            b.resid.as_deref(),
            Some(&[-2.5, 4.0, SIGNED_NOT_TAKEN, -1.0][..])
        );
        assert!(b.reads_resid());
        assert!(b.warm_scale().flatten().is_some_and(|s| s > 0.0));
    }
}
