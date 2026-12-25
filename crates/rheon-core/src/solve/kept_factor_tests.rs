//! The factor a definite solve keeps between calls, held where an output
//! cannot show it: a factor made anew gives the same numbers, only slower.

use super::*;

/// The space of a factor is made once per order and written over after: a
/// second system of the order, definite or not, makes none.
#[test]
fn a_second_system_of_the_order_is_factorized_in_the_kept_space() {
    let made = || FACTORS_MADE.with(std::cell::Cell::get);
    let mut solves = Solves::default();
    let mut out = Vec::new();
    let a = [4.0, 1.0, 1.0, 3.0];
    let before = made();
    assert!(solve_definite_in(
        &mut solves,
        &a,
        &[1.0, 2.0],
        2,
        1,
        0.0,
        &mut out
    ));
    assert_eq!(made(), before + 1);
    let b = [5.0, 2.0, 2.0, 6.0];
    assert!(solve_definite_in(
        &mut solves,
        &b,
        &[1.0, 2.0],
        2,
        1,
        0.0,
        &mut out
    ));
    let singular = [1.0, 1.0, 1.0, 1.0];
    assert!(!solve_definite_in(
        &mut solves,
        &singular,
        &[1.0, 2.0],
        2,
        1,
        0.0,
        &mut out
    ));
    assert_eq!(made(), before + 1);
}
