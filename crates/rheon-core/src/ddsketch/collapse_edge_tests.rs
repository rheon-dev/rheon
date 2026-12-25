//! The band collapse at the guarded edge of each tail. A pair of buckets at
//! an end may merge where its mass lies strictly outside the requested bands,
//! "strictly" with a slack: the lower tail takes a pair whose share from
//! below is under `p_lo_outer (1 - 1e-9)`, the upper one a pair with less
//! than `(1 - p_hi_outer) (1 - 1e-9)` of the weight from its lower end up.
//! Each test puts a pair's share on that edge to the bit.

use super::*;

/// The slack on a tail's edge, `collapse_outside_band`'s own.
const GUARD: f64 = 1.0 - 1.0e-9;

fn map() -> Mapping {
    Mapping::new(0.02).unwrap()
}

/// One bucket a weight, at `sign * 2^i`: weights by ascending magnitude.
fn one_sign(sign: f64, weights: &[f64]) -> DdSketch {
    let m = map();
    let mut d = DdSketch::default();
    for (i, &w) in weights.iter().enumerate() {
        d.add(&m, Slot::of(&m, sign * 2f64.powi(i as i32)), w, false);
    }
    d
}

/// A lower-tail pair exactly on the guarded edge is inside the band: not
/// merged, so the plain collapse runs, which merges another pair. The edge is
/// a convention (the slack is chosen by hand, and `<` rather than `<=` says
/// nothing of the sketch); this test pins the one chosen.
#[test]
fn a_pair_on_the_lower_tails_guarded_edge_is_not_merged() {
    let p = 0.5;
    let v = p * GUARD;
    // Negative values only: the two largest magnitudes are the lowest values,
    // and hold exactly `v` of a total of exactly 1.
    let d = one_sign(-1.0, &[1.0 - v, v / 2.0, v / 2.0]);
    let weights: f64 = d.neg.w.iter().sum();
    assert_eq!(weights, 1.0);
    assert_eq!(d.neg.w[1] + d.neg.w[2], v);

    let mut plain = d.clone();
    assert!(plain.neg.collapse_lowest());
    let mut tail = d.clone();
    assert!(tail.neg.collapse_highest());

    let mut at = d.clone();
    assert!(at.collapse_outside_band(p, p, 1.0, 1.0));
    assert_eq!(at, plain, "a pair on the guarded edge is inside the band");
    // One step of the level up, the same pair is under the edge and merges.
    let mut past = d.clone();
    assert!(past.collapse_outside_band(p.next_up(), p.next_up(), 1.0, 1.0));
    assert_eq!(past, tail);
}

/// An upper-tail pair exactly on the guarded edge is inside the band, as the
/// lower one's is: the plain collapse runs. A convention of the same kind,
/// pinned as chosen.
#[test]
fn a_pair_on_the_upper_tails_guarded_edge_is_not_merged() {
    // A level whose edge `g` has `1 - (1 - g) == g` in the doubles, so the
    // share above the pair lands on the edge to the bit.
    let p: f64 = 0.749_999_999_749_977_8;
    let g = (1.0 - p) * GUARD;
    assert_eq!(1.0 - (1.0 - g), g);
    let d = one_sign(1.0, &[1.0 - g, g / 2.0, g / 2.0]);
    let weights: f64 = d.pos.w.iter().sum();
    assert_eq!(weights, 1.0);
    assert_eq!(d.pos.w[1] + d.pos.w[2], g);

    let mut plain = d.clone();
    assert!(plain.pos.collapse_lowest());
    let mut tail = d.clone();
    assert!(tail.pos.collapse_highest());

    let mut at = d.clone();
    assert!(at.collapse_outside_band(0.0, 0.0, p, p));
    assert_eq!(at, plain, "a pair on the guarded edge is inside the band");
    // One step of the level down, the same pair is under the edge and merges.
    let mut past = d.clone();
    assert!(past.collapse_outside_band(0.0, 0.0, p.next_down(), p.next_down()));
    assert_eq!(past, tail);
}
