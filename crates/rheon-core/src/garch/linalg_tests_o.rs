//! Dykstra's stop (the survivors of a mutation sweep, 2026-12-24).

use super::HalfSpaces;

/// Coupled constraints over coordinates near `10⁷`: each moves by its own
/// rounding at every sweep, and the stop, held to each coordinate's own size,
/// is still reached.
#[test]
fn large_coordinates_still_reach_the_stop() {
    let set = HalfSpaces {
        a: vec![1.0, 1.0, 1.0, -1.0],
        b: vec![50_825_918.403_564_36, 29_503_982.821_425_833],
        n: 2,
    };
    let x = [-93_413_031.869_680_67, -99_452_523.325_950_31];
    let (y, stopped) = set.dykstra(&x, true);
    assert!(stopped && set.holds(&y, 1e-12), "{y:?}");
}
