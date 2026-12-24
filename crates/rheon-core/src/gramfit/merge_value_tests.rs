//! The merged Kish size where a part cannot say its own.

use super::*;
use crate::gramfit::merge_tests::{gram_of, rows};

/// A part with weight and no Kish size (not a positive finite number) leaves
/// the merged size unknown, rather than counting its weight and none of its
/// rows.
#[test]
fn a_part_that_cannot_count_its_rows_leaves_the_merged_size_unknown() {
    let (a, b) = (gram_of(&rows(1, 40, 3, 0.0)), gram_of(&rows(2, 30, 3, 0.0)));
    let cols = [0, 1, 2];
    let merged = |first: &OwnedGram| merge(&[first.arrays(), b.arrays()], &cols, None);
    assert!(merged(&a).target_n_kish[0].is_finite());
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut part = a.clone();
        part.target_n_kish[0] = bad;
        assert!(merged(&part).target_n_kish[0].is_nan(), "{bad}");
        let within = merge_within(&[part.arrays(), b.arrays()], &cols, None);
        assert!(within.target_n_kish[0].is_nan(), "within {bad}");
    }
}
