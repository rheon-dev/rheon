//! Cook's distance against its definition, the rows it is not defined at,
//! and whether DFBETAS wrote anything.

use super::*;

fn spread(w: f64, q: f64) -> Influence {
    let mut i = Influence::new();
    (i.w, i.q) = (w, q);
    i
}

/// `w = 2`, `h_unit = 0.5`, `e = 3`: `h = 1`, `v² = 9`. A spread of weight 4
/// and sum 8 decayed by half: `W = 4`, `Q = 13`, so `D = 9 / (3 · 13/4)`.
#[test]
fn cooks_distance_is_its_definition() {
    let i = spread(4.0, 8.0);
    let d = i.cooks_distance(3.0, 0.5, 2.0, 0.5, 3).unwrap();
    assert_eq!(d, 9.0 / (3.0 * (13.0 / 4.0)));
}

#[test]
fn cooks_distance_is_undefined_without_a_row_or_a_spread() {
    let i = spread(4.0, 8.0);
    assert_eq!(i.cooks_distance(3.0, 0.5, 0.0, 0.5, 3), None);
    assert_eq!(i.cooks_distance(3.0, 0.5, -1.0, 0.5, 3), None);
    assert_eq!(i.cooks_distance(3.0, 0.5, 2.0, 0.0, 3), None);
    assert_eq!(i.cooks_distance(3.0, 0.5, 2.0, 0.5, 0), None);
    assert_eq!(spread(0.0, 1.0).cooks_distance(3.0, 0.5, 2.0, 0.5, 3), None);
    assert_eq!(spread(4.0, 0.0).cooks_distance(3.0, 0.5, 2.0, 0.5, 3), None);
    // A spread that the decay takes to 0 has no mean square.
    let tiny = spread(1.0, 1e-300);
    assert_eq!(tiny.cooks_distance(0.0, 0.5, 1.0, 1e-300, 3), None);
}

#[test]
fn dfbetas_say_whether_any_was_written() {
    let i = spread(4.0, 8.0);
    let mut out = [0.0; 2];
    let gix = [0.5, 0.0];
    let diag = [2.0, 1.0];
    assert!(i.dfbetas_into(3.0, 0.5, 2.0, &gix, &diag, &mut out));
    assert!(out[0].is_finite());
    assert!(!i.dfbetas_into(3.0, 0.5, 0.0, &gix, &diag, &mut out));
    assert!(out.iter().all(|v| v.is_nan()));
}
