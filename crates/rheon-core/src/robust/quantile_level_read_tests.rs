//! The held rows' residuals kept from row to row, and each step of the read of
//! the rows held.

use super::*;

/// One feature: rows `(x, y)` of weight 1 as a buffer holds them, no decay.
fn buffer(xy: &[(f64, f64)]) -> Vec<f64> {
    xy.iter()
        .flat_map(|&(x, y)| [x, y, 1.0, 1.0, 1.0])
        .collect()
}

/// While the coefficients stand only the rows since the last call are read;
/// at new ones, and where rows are gone, every row is read again.
#[test]
fn the_residuals_kept_are_read_once_a_row_while_the_fit_stands() {
    let three = buffer(&[(0.0, 1.0), (1.0, 2.0), (2.0, 4.0)]);
    // The same places with other targets: what is kept does not move.
    let changed = buffer(&[(0.0, 9.0), (1.0, 9.0), (2.0, 9.0)]);
    let grown = buffer(&[(0.0, 9.0), (1.0, 9.0), (2.0, 9.0), (3.0, 7.0)]);
    let rows = |b: &'static str| {
        let buf = match b {
            "three" => &three,
            "changed" => &changed,
            _ => &grown,
        };
        Rows::new(buf, &[], 1)
    };
    let mut held = HeldResiduals::default();
    let b = [0.0, 1.0];
    held.update(&rows("three"), &b, true);
    assert_eq!(held.of(&rows("three"), &b), Some(&[1.0, 1.0, 2.0][..]));
    held.update(&rows("changed"), &b, true);
    assert_eq!(held.of(&rows("changed"), &b), Some(&[1.0, 1.0, 2.0][..]));
    held.update(&rows("grown"), &b, true);
    assert_eq!(held.of(&rows("grown"), &b), Some(&[1.0, 1.0, 2.0, 4.0][..]));
    // Fewer rows than are kept: all of them again.
    held.update(&rows("three"), &b, true);
    assert_eq!(held.of(&rows("three"), &b), Some(&[1.0, 1.0, 2.0][..]));
    held.update(&rows("changed"), &[1.0, 0.0], true);
    let at_one = [1.0, 0.0];
    assert_eq!(held.of(&rows("changed"), &at_one), Some(&[8.0; 3][..]));
    // Of another fit, or of other rows, they are not.
    assert_eq!(held.of(&rows("changed"), &b), None);
    assert_eq!(held.of(&rows("grown"), &at_one), None);
}

/// A distance of 0 with no standard error to it is no level: at a `τ` at the
/// edge of the doubles the standard error itself rounds to 0.
#[test]
fn no_distance_and_no_error_keep_nothing() {
    assert_eq!(kept(0.0, 5e-324, 0.25), 0.0);
}
