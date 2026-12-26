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

/// Rows `(x, y, w)` as a buffer holds them, oldest first, no decay.
fn weighted(rows: &[(f64, f64, f64)]) -> Vec<f64> {
    rows.iter()
        .flat_map(|&(x, y, w)| [x, y, w, 1.0, 1.0])
        .collect()
}

/// A row of no more than `2⁻⁴⁰` of the heaviest row's weight is left out of
/// the read: its residual, finite or not, is not looked at. Above that it is.
#[test]
fn a_row_at_the_forgotten_share_is_not_read() {
    let recent = [
        (0.0, 2.0, 1.0),
        (1.0, 1.0, 1.0),
        (2.0, 3.0, 1.0),
        (3.0, 2.5, 1.0),
    ];
    let read = |old: Option<f64>| {
        let mut rows: Vec<_> = old.map(|w| (0.0, f64::INFINITY, w)).into_iter().collect();
        rows.extend(recent);
        let buf = weighted(&rows);
        held_level(&Rows::new(&buf, &[], 1), &[0.0, 0.0], None, true, 0.5)
    };
    let alone = read(None);
    assert!(alone > 0.5, "{alone}");
    assert_eq!(read(Some(0.5f64.powi(40))), alone);
    assert_eq!(read(Some(0.5f64.powi(41))), alone);
    // Above the share the row is read, and no fit off the doubles has a level.
    assert_eq!(read(Some(0.5f64.powi(39))), 0.0);
}

/// The held level of six rows of targets `ys` about a fit of 0, at weights
/// `unit` times `[1, 2, 1, 4, 1, 1]`, and whether the weights were taken in
/// other units.
fn read_in(ys: [f64; 6], unit: f64) -> (f64, usize) {
    let rows: Vec<_> = ys
        .iter()
        .zip([1.0, 2.0, 1.0, 4.0, 1.0, 1.0])
        .enumerate()
        .map(|(i, (&y, w))| (i as f64, y, unit * w))
        .collect();
    let buf = weighted(&rows);
    let before = RESCALED.with(Cell::get);
    let level = held_level(&Rows::new(&buf, &[], 1), &[0.0, 0.0], None, true, 0.5);
    (level, RESCALED.with(Cell::get) - before)
}

/// The level does not depend on the weights' unit, down to weights whose
/// squares are 0 in the doubles; only where the sum of squares is near that
/// are the weights taken in units of the heaviest. With every row above the
/// fit, and with two near it, whose spread is by their weight.
#[test]
fn the_held_level_is_the_same_in_any_unit_of_weight() {
    for ys in [
        [2.0, 1.0, 3.0, 2.5, 1.5, 4.0],
        [2.0, 1.0, 0.01, 2.5, -0.02, 4.0],
    ] {
        let (level, rescaled) = read_in(ys, 1.0);
        assert!(level > 0.1, "{level}");
        assert_eq!(rescaled, 0);
        // A sum of squares of 2.4e-197 is taken as it is.
        assert_eq!(read_in(ys, 1e-99).1, 0);
        for unit in [1e-101, 1e-170, 1e-300] {
            let (got, rescaled) = read_in(ys, unit);
            assert_eq!(rescaled, 1, "{unit}");
            assert!((got - level).abs() < 1e-12 * level, "{unit}: {got} {level}");
        }
    }
}

/// A residual that is no number, among numbers, leaves no level.
#[test]
fn a_residual_off_the_doubles_leaves_no_level() {
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        for at in [0, 3] {
            let mut rows: Vec<_> = (0..4).map(|i| (f64::from(i), 2.0, 1.0)).collect();
            rows[at].1 = bad;
            let buf = weighted(&rows);
            let got = held_level(&Rows::new(&buf, &[], 1), &[0.0, 0.0], None, true, 0.5);
            assert_eq!(got, 0.0, "{bad} {at}");
        }
    }
}

/// How far a value is spread is read from its neighbours, however far past the
/// values near 0 they lie. Here a row's weight is `0.4`, and from the value at
/// 5 it is made up of the one at 19 (`0.2`, 14 off) and half of the one at -10
/// (15 off).
#[test]
fn a_neighbour_far_past_the_values_near_0_still_counts() {
    let (under, over) = either_side_of_0(
        &[5.0, -10.0, 19.0],
        &[0.4, 0.4, 0.2],
        0.4,
        0.4,
        &mut Vec::new(),
        &mut [Side::default(), Side::default()],
    );
    let g = (0.2 * 14.0 + 0.2 * 15.0) / 0.4;
    let want = 0.4 + 0.4 * (0.5 - 5.0 / g);
    assert!((under - want).abs() < 1e-12, "{under} {want}");
    assert!((under + over - 1.0).abs() < 1e-12);
}

/// Once a row's weight lies nearer 0 than a value, it is whole on its side and
/// its neighbours are not read: with rows of one weight and a row's weight of
/// one of them, only the value nearest 0 is, whichever side it is on.
#[test]
fn only_values_within_a_rows_weight_of_0_read_their_neighbours() {
    // The nearest to -1 is 3, 4 off: a quarter of it is over 0, and with that
    // the value nearest 0 is a row's weight exactly.
    for (sign, want) in [(1.0, (2.75, 3.25)), (-1.0, (3.25, 2.75))] {
        let r = [-1.0, 3.0, -6.0, 8.0, -10.0, 12.0].map(|r| sign * r);
        let before = SPREAD_ASKED.with(Cell::get);
        assert_eq!(
            either_side_of_0(
                &r,
                &[1.0; 6],
                1.0,
                1.0,
                &mut Vec::new(),
                &mut [Side::default(), Side::default()],
            ),
            want,
            "{sign}"
        );
        assert_eq!(SPREAD_ASKED.with(Cell::get) - before, 1, "{sign}");
    }
}
