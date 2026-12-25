//! Which reads of the [`HeldMedian`] come from the tree and which walk the
//! definition: the answer is the same either way, so a tree read that is
//! wrong, or a check of it that is, shows only in the walks counted.

use super::*;

fn walks() -> usize {
    FALLBACKS.with(std::cell::Cell::get)
}

/// Whether a read of the centred MAD walked, and the read.
fn mad_walks(h: &HeldMedian) -> (bool, Option<f64>) {
    let before = walks();
    let mad = h.centered_mad(0);
    (walks() > before, mad)
}

/// A hold whose rows all weigh nothing has no median, and reads none without
/// walking them.
#[test]
fn rows_that_all_weigh_nothing_are_read_without_a_walk() {
    let mut h = HeldMedian::new(1);
    for e in [1.0, 2.0, 3.0] {
        h.insert(0, e, 1.0);
    }
    h.decay(0.0);
    let before = walks();
    assert_eq!((h.median(0), h.centered_mad(0)), (None, None));
    assert_eq!(walks(), before);
}

/// A crossing clear of the margin reads from the tree at weights far below
/// 1, the first row's included, whose sum below is 0.
#[test]
fn a_single_row_of_an_inexact_weight_is_read_without_a_walk() {
    let mut h = HeldMedian::new(1);
    h.insert(0, 1.0, 0.1);
    assert!(!h.trees[0].exact);
    let before = walks();
    assert_eq!(h.median(0), Some(1.0));
    assert_eq!(walks(), before);
}

/// With every sum exact, the quarter of the weight is a double too: the
/// quarter's read needs no margin, at a crossing that sits on it.
#[test]
fn an_exact_quarter_crossing_needs_no_margin() {
    let mut h = HeldMedian::new(1);
    for e in [1.0, 2.0, 3.0, 4.0] {
        h.insert(0, e, 1.0);
    }
    let before = walks();
    assert_eq!(h.trees[0].quantile(0.25), Some(1.0));
    assert_eq!(walks(), before);
}

/// The held weights of the five rows at `-10, -1, 0, 1, 10`, each a multiple
/// of `g = 2^-46` summing to 16: the median is 0, the centred MAD 1, the
/// weight within 1 of 0 the middle three's and strictly within it the
/// middle one's. The tree's sums are not exact there (`g` is off the
/// `2^-20` grid), and the margin, `4 (5 + 256) u · 16`, is `261 g`.
fn five_rows(held: [f64; 5]) -> HeldMedian {
    let mut h = HeldMedian::new(1);
    for (e, w) in [-10.0, -1.0, 0.0, 1.0, 10.0].into_iter().zip(held) {
        h.insert_signed(0, e, 0.5 * w);
    }
    assert_eq!(h.weights(0).iter().map(|r| r.1).sum::<f64>(), 16.0);
    assert_eq!(h.weights(0).iter().map(|r| r.1).collect::<Vec<_>>(), held);
    assert!(!h.trees[0].exact);
    h
}

const G: f64 = 1.0 / (1u64 << 46) as f64;

/// The weight within the MAD is `x` over half: the read walks while `x` is
/// inside the margin of `261 g`, and comes from the tree once clear of it.
#[test]
fn a_centred_mad_walks_where_the_weight_within_it_is_inside_the_margin() {
    let at = |x: f64| five_rows([1.0, 1.0, 6.5, 0.5 + x, 7.0 - x]);
    assert_eq!(mad_walks(&at(100.0 * G)), (true, Some(1.0)));
    assert_eq!(mad_walks(&at(600.0 * G)), (false, Some(1.0)));
}

/// The weight strictly within the MAD is `y` under half: the read walks while
/// `y` is at most the margin, the margin itself included, and comes from the
/// tree past it.
#[test]
fn a_centred_mad_walks_where_the_weight_under_it_is_inside_the_margin() {
    let at = |y: f64| five_rows([1.0, 1.0, 8.0 - y, 1.0, 5.0 + y]);
    assert_eq!(mad_walks(&at(100.0 * G)), (true, Some(1.0)));
    assert_eq!(
        mad_walks(&at(261.0 * G)),
        (true, Some(1.0)),
        "at the margin"
    );
    assert_eq!(mad_walks(&at(262.0 * G)), (false, Some(1.0)));
    assert_eq!(mad_walks(&at(600.0 * G)), (false, Some(1.0)));
}

/// A signed residual is held at any finite value and a finite weight above 0,
/// and nothing else is.
#[test]
fn a_signed_row_is_held_only_at_a_finite_e_and_a_positive_weight() {
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    let mut h = HeldMedian::new(1);
    h.insert_signed(0, -3.0, 2.0);
    for (e, w) in [
        (3.0, 0.0),
        (3.0, -1.0),
        (3.0, inf),
        (3.0, nan),
        (inf, 1.0),
        (-inf, 1.0),
        (nan, 1.0),
    ] {
        h.insert_signed(0, e, w);
        assert_eq!(h.weights(0), [(-3.0, 4.0)], "e {e} at {w}");
    }
    assert_eq!(h.median(0), Some(-3.0));
}
