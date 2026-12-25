//! A sketch of a loaded state is cut to its bound only where its count is all
//! that is wrong with it.

use super::*;

/// Centroids of weight 1 beside a total weight of 0 are damage, not the
/// overlong sketch an earlier release saved: it is left as it is, for the
/// shape check to refuse.
#[test]
fn a_sketch_of_no_weight_is_left_for_the_shape_check_to_refuse() {
    let n = MAX_LOADED_CENTROIDS + 1;
    let held: Vec<(f64, f64)> = (0..n).map(|i| (i as f64, 1.0)).collect();
    let mut d = MiniDigest {
        centroids: held.clone(),
        w_sum: 0.0,
        lo: 0.0,
        hi: n as f64,
    };
    d.cut_loaded(MAX_LOADED_CENTROIDS, MAX_BLOCK_CENTROIDS);
    assert_eq!(d.centroids, held);
    assert!(!d.has_shape(MAX_LOADED_CENTROIDS));
}
