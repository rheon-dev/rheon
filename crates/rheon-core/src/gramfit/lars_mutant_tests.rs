//! A column is collinear by its share of its own diagonal, whatever its
//! size.

use super::Factor;

#[test]
fn a_collinear_column_is_refused_at_any_scale() {
    let s = 1e6;
    let c = 1.0 - 5e-15;
    let mut f = Factor::default();
    assert!(f.push(&[], s, false));
    assert!(!f.push(&[s * c], s, false));
    // A third of a half is no share of 1e-12 or less.
    assert!(f.push(&[s * 0.5], s, false));
}
