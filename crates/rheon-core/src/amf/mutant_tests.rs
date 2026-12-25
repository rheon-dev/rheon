//! The forest's shared pieces held to their definitions: the split heap's key,
//! the stable CTW mixture, a box's extension, the proportional cut draw and the
//! settings both models refuse.

use super::*;
use crate::philox::{DrawStream, LANE_AMF_CUT};

fn reader(row: u64) -> LaneReader {
    DrawStream::new(3, 5, 7).reader(LANE_AMF_CUT, row, 0)
}

/// A split key is equal to another only where both the time and the node are:
/// what `Ord` calls `Equal` is what `==` calls equal.
#[test]
fn a_split_key_is_equal_only_to_a_key_of_the_same_time_and_node() {
    let k = |time: f64, idx: usize| SplitKey { time, idx };
    assert!(k(1.5, 2) == k(1.5, 2));
    assert!(k(1.5, 2) != k(2.5, 2));
    assert!(k(1.5, 2) != k(1.5, 3));
    assert!(k(1.5, 2) != k(2.5, 3));
    for (a, b) in [(k(1.5, 2), k(1.5, 2)), (k(1.5, 2), k(1.5, 3))] {
        assert_eq!(a == b, a.cmp(&b) == Ordering::Equal);
    }
}

/// `ln(½eᵃ + ½eᵇ)` does not depend on the order of its arguments, and where
/// one argument is so far below the other that its exponential is below the
/// smallest double, or is `-inf`, what is left is the other less `ln 2`.
#[test]
fn the_mixture_is_the_larger_term_less_ln_2_beside_a_vanishing_one() {
    let ln2 = std::f64::consts::LN_2;
    for (a, b) in [(1000.0, 0.0), (-3.0, -900.0), (2.0, f64::NEG_INFINITY)] {
        let want = a - ln2;
        for got in [log_avg_exp(a, b), log_avg_exp(b, a)] {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{a} {b}: {got}"
            );
        }
    }
    // Moderate terms: the definition written out.
    for (a, b) in [(0.3, -1.7), (-2.0, -2.0), (-4.0, 1.0)] {
        let want = (0.5 * f64::exp(a) + 0.5 * f64::exp(b)).ln();
        assert!((log_avg_exp(a, b) - want).abs() < 1e-14);
        assert!((log_avg_exp(b, a) - want).abs() < 1e-14);
    }
}

/// The extension of `x` outside a box is the sum of how far each coordinate
/// stands past its bound, on either side, and 0 inside.
#[test]
fn a_box_extension_sums_the_distance_outside_on_both_sides() {
    let (lo, hi) = ([-1.0, 2.0, 0.0], [1.0, 3.0, 4.0]);
    assert_eq!(range_extension(&lo, &hi, &[0.0, 2.5, 4.0]), 0.0);
    assert_eq!(range_extension(&lo, &hi, &[4.0, 2.5, 1.0]), 3.0);
    assert_eq!(range_extension(&lo, &hi, &[-3.0, 2.5, 1.0]), 2.0);
    assert_eq!(
        range_extension(&lo, &hi, &[4.0, -1.0, 6.0]),
        3.0 + 3.0 + 2.0
    );
}

/// The cut's feature is drawn by inverting the cumulative distribution of the
/// per-feature extensions with the reader's first uniform, and its threshold
/// lies the second uniform of the way across that feature's gap.
#[test]
fn the_cut_is_drawn_by_the_extensions_and_placed_uniformly_in_the_gap() {
    let lo = [0.0, 1.0, -2.0, 0.0];
    let hi = [1.0, 2.0, -1.0, 1.0];
    // Feature 0 is past its upper bound by 1, feature 2 below its lower by 3,
    // feature 1 past its upper by 2; feature 3 is inside.
    let x = [2.0, 4.0, -5.0, 0.5];
    let ext = [1.0, 2.0, 3.0, 0.0];
    let eta = range_extension(&lo, &hi, &x);
    assert_eq!(eta, 6.0);
    let mut drawn = [0usize; 4];
    for row in 0..600 {
        let mut preview = reader(row);
        let (u1, u2) = (preview.next_u01(), preview.next_u01());
        let (f, thr, right) =
            sample_cut_feature(&lo, &hi, &x, eta, &mut reader(row)).expect("an extension");
        let mut cum = 0.0;
        let want_f = (0..4)
            .find(|&j| {
                cum += ext[j];
                ext[j] > 0.0 && cum >= u1 * eta
            })
            .unwrap();
        assert_eq!(f, want_f, "row {row}");
        drawn[f] += 1;
        assert_eq!(right, x[f] > hi[f]);
        let (a, b) = if right { (hi[f], x[f]) } else { (x[f], lo[f]) };
        let want = a + u2 * (b - a);
        assert!((thr - want).abs() < 1e-14, "row {row}: {thr} {want}");
        assert!(a <= thr && thr <= b);
    }
    // Proportional to 1 : 2 : 3, and never the feature inside its bounds.
    assert_eq!(drawn[3], 0);
    assert!(drawn[0] < drawn[1] && drawn[1] < drawn[2], "{drawn:?}");
}

/// A gap wider than the largest double takes its threshold as the mixture
/// `lo (1 - u) + hi u`, inside the gap.
#[test]
fn a_gap_that_overflows_is_still_cut_inside_it() {
    let m = f64::MAX;
    let (lo, hi) = ([-m], [-0.5 * m]);
    let x = [0.75 * m];
    let mut seen_above = false;
    for row in 0..64 {
        let mut preview = reader(row);
        let (_, u) = (preview.next_u01(), preview.next_u01());
        let (f, thr, right) =
            sample_cut_feature(&lo, &hi, &x, m, &mut reader(row)).expect("an extension");
        assert_eq!((f, right), (0, true));
        // From `-m/2` to `3m/4`, in units of `m`.
        let want = -0.5 * (1.0 - u) + 0.75 * u;
        assert!(
            (thr / m - want).abs() < 1e-14,
            "row {row}: {} {want}",
            thr / m
        );
        seen_above |= thr > 0.0;
    }
    assert!(seen_above);
}

fn refused(n_features: usize, n_estimators: usize, step: f64, min_b: u64, cap: u64) -> String {
    let mut no = crate::Refusals::new();
    validate_amf_common(
        "amf",
        n_features,
        n_estimators,
        step,
        None,
        0.0,
        None,
        min_b,
        cap,
        &mut no,
    );
    no.finish().err().unwrap_or_default()
}

/// The step must be finite and above 0, each side of both.
#[test]
fn a_step_that_is_not_finite_and_above_0_is_refused() {
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(refused(1, 1, bad, 0, 1).contains("step must be"), "{bad}");
    }
    assert_eq!(refused(1, 1, f64::MIN_POSITIVE, 0, 1), "");
}

/// A cap too small for one root a tree is refused where the model has a
/// feature and a tree to need it for, and only then: a cap of exactly that
/// size is enough, and a model already refused for having no features or no
/// trees is not also told its cap is too small.
#[test]
fn the_cap_refusal_needs_a_feature_and_a_tree_and_a_cap_below_the_need() {
    let cap_refused = |nf, ne, min_b, cap| refused(nf, ne, 1.0, min_b, cap).contains("is below");
    assert!(cap_refused(1, 1, 100, 99));
    assert!(!cap_refused(1, 1, 100, 100));
    assert!(!cap_refused(1, 1, 100, 101));
    assert!(!cap_refused(0, 1, 100, 10));
    assert!(!cap_refused(1, 0, 100, 10));
}
