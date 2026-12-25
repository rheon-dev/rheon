//! The bytes a budget counts of the lag moments are those of the moments a
//! snapshot takes.

use super::*;
use crate::Footprint;

/// About the running means and about the origin, with every cross lag and
/// with one, before a row and after several.
#[test]
fn the_lag_bytes_are_the_moments_footprint() {
    for about_origin in [false, true] {
        for cross in [None, Some(vec![2])] {
            let mut m =
                MarginalLags::with_origin(3, 2, vec![1, 2, 5], cross.clone(), false, about_origin)
                    .unwrap();
            for i in 0..8 {
                assert_eq!(
                    m.moments_bytes(),
                    m.moments().footprint(),
                    "origin {about_origin} cross {cross:?} row {i}"
                );
                let t = f64::from(i);
                m.push(&[t, -t, 2.0 * t], &[Some(t), None]);
            }
        }
    }
}
