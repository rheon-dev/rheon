//! A bounded [`EwQuantile`] whose median is 0, told to keep its band with the
//! heavier side ([`EwQuantile::hold_the_heavier`]; PLAN 1088), against the
//! weighted median computed from every row held.

use super::*;

const OCTAVES: u32 = 8;
/// The buckets a full band spans past its first.
const SPAN: i32 = 2 * 8 * 64;
/// And those it has either side of a value it moved to.
const ARM: i32 = 8 * 64;

fn sketch(by_weight: bool) -> EwQuantile {
    let mut q = EwQuantile::bounded(&[0.5], OCTAVES).unwrap();
    q.hold_the_heavier(by_weight);
    q
}

/// The smallest value at which the cumulative weight reaches the share `p` of
/// the total, each row's weight `lam` to its age.
fn quantile(rows: &[f64], lam: f64, p: f64) -> f64 {
    let n = rows.len() as i32;
    let mut held: Vec<(f64, f64)> = rows
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, lam.powi(n - 1 - i as i32)))
        .collect();
    held.sort_by(|a, b| a.0.total_cmp(&b.0));
    let target = p * held.iter().map(|h| h.1).sum::<f64>();
    let mut cum = 0.0;
    for (v, w) in held {
        cum += w;
        if cum >= target {
            return v;
        }
    }
    unreachable!("the share is reached by the last row")
}

fn bucket(v: f64) -> i32 {
    EwQuantile::index(v)
}

/// Residuals of 0 and, one in five, of `1e-287`, then residuals of ordinary
/// size: the band moves up to them as they come to outweigh the others, and
/// two half-lives on the median is exact to the sketch's `α`, past the rank of
/// what had folded into the band's top before it moved: at most the light
/// side's own weight, a fifth of the total then and halved with each half-life.
/// Reaching up from the lowest value it reads under `1e-270`.
#[test]
fn a_band_held_by_weight_reads_the_median_that_leaves_zero() {
    let lam = 0.5_f64.powf(1.0 / 60.0);
    let (mut held, mut old) = (sketch(true), sketch(false));
    let mut rows = Vec::new();
    let mut late = 0;
    for i in 0..600 {
        let v = match i {
            0..300 if i % 5 == 0 => 1e-287 * f64::from(1 + i % 7),
            0..300 => 0.0,
            _ => 0.01 * f64::from(1 + i * 37 % 101),
        };
        rows.push(v);
        for q in [&mut held, &mut old] {
            q.age(lam);
            q.add(v, 1.0);
        }
        assert!((held.total - held.zero - held.buckets.iter().sum::<f64>()).abs() < 1e-9);
        let got = held.get(0).unwrap();
        if i >= 420 {
            late += 1;
            let folded = 0.2 * lam.powi(i - 299);
            let (low, high) = (
                quantile(&rows, lam, 0.5 - folded),
                quantile(&rows, lam, 0.5),
            );
            assert!(
                low * 0.992 <= got && got <= high * 1.008,
                "{i}: {got}, {low} to {high}"
            );
            assert!(high / low < 1.3, "{i}: {low} to {high}");
            assert!(old.get(0).unwrap() < 1e-270, "{i}");
        }
    }
    assert_eq!(late, 180);
}

/// The weights either side of the decision: a value past the band's top moves
/// it where the weight past the top is more than the weight that folds, and
/// counts in the top bucket where the two are equal.
#[test]
fn a_value_past_the_top_moves_the_band_only_where_it_outweighs_what_folds() {
    let far = bucket(1.0);
    for (w, moved) in [(1.0, false), (1.0 + 1e-9, true)] {
        let mut q = sketch(true);
        q.add(0.0, 10.0);
        q.add(1e-9, 1.0);
        q.add(1.0, w);
        let lo = bucket(1e-9);
        if moved {
            assert_eq!((q.lo, q.end()), (far - ARM, far));
            assert_eq!((q.buckets[0], q.buckets[ARM as usize]), (1.0, w));
        } else {
            assert_eq!((q.lo, q.end()), (lo, lo + SPAN));
            assert_eq!((q.buckets[0], q.buckets[SPAN as usize]), (1.0, 1.0));
            // The next one: the top holds the first's weight, and both count.
            q.add(1.0, 1e-9);
            assert_eq!((q.lo, q.end()), (far - ARM, far));
            // The first, counted at the old band's top, folds with the rest.
            assert_eq!(q.buckets[0], 2.0);
        }
    }
}

/// Only what folds is weighed against a value past the top: buckets the moved
/// band still holds are on neither side.
#[test]
fn weight_the_moved_band_still_holds_does_not_hold_it() {
    let mut q = sketch(true);
    q.add(0.0, 100.0);
    q.add(1e-3, 0.5);
    q.add(1.0, 20.0);
    // An octave past the top: the band that reaches eight below it holds
    // the 1.0 and folds the 1e-3, 0.5 to the value's 1.
    let v = 1e-3 * 2.0_f64.powi(17);
    q.add(v, 1.0);
    assert_eq!(q.end(), bucket(v));
    assert_eq!(q.lo, bucket(v) - ARM);
    assert_eq!(q.buckets[0], 0.5);
    assert_eq!(q.buckets[(bucket(1.0) - q.lo) as usize], 20.0);
}

/// A value far below the band counts at the band's low end until the weight
/// there is more than the move would fold from above it; without the rule the
/// band goes down for any.
#[test]
fn a_value_far_below_moves_the_band_only_where_it_outweighs_what_folds() {
    let (top, tiny) = (bucket(1.5), bucket(1e-287));
    let filled = |by_weight| {
        let mut q = sketch(by_weight);
        q.add(0.0, 10.0);
        q.add(1.0, 2.0);
        q.add(1.5, 1.0);
        q
    };
    let mut q = filled(true);
    q.add(1e-287, 2.0);
    // The band is filled down from its top, and nothing in it folds.
    assert_eq!((q.lo, q.end()), (top - SPAN, top));
    assert_eq!((q.buckets[0], q.buckets[SPAN as usize]), (2.0, 1.0));
    assert_eq!(q.buckets[(bucket(1.0) - q.lo) as usize], 2.0);
    // At equal weights it stays, and a hair past them it goes.
    q.add(1e-287, 1.0);
    assert_eq!((q.lo, q.buckets[0]), (top - SPAN, 3.0));
    q.add(1e-287, 1e-9);
    assert_eq!((q.lo, q.end()), (tiny, tiny + ARM));
    assert_eq!(q.buckets[0], 1e-9);
    assert_eq!(*q.buckets.last().unwrap(), 6.0);

    let mut old = filled(false);
    old.add(1e-287, 1e-9);
    assert_eq!(old.lo, tiny);
}

/// While the median is above 0, and on values within the band, the rule
/// changes no bucket.
#[test]
fn the_rule_is_for_a_median_of_zero_alone() {
    let (mut a, mut b) = (sketch(true), sketch(false));
    for i in 0..4000_u32 {
        let v = f64::from(i * 7919 % 1013) * 2.0_f64.powi((i * 31 % 40) as i32 - 20);
        for q in [&mut a, &mut b] {
            q.age(0.99);
            q.add(v, 1.0);
        }
        assert_eq!((a.lo, &a.buckets, &a.at), (b.lo, &b.buckets, &b.at));
    }
    assert!(a.at[0].is_some());
}

/// The rule goes with a cleared sketch and a saved one, is refused on a sketch
/// without a band, and writes nothing where it is off.
#[test]
fn the_rule_is_kept_by_a_clear_and_a_save() {
    let mut q = sketch(true);
    q.add(1.0, 1.0);
    let name = b"band_by_weight";
    let has = |q: &EwQuantile| {
        rmp_serde::to_vec_named(q)
            .unwrap()
            .windows(name.len())
            .any(|w| w == name)
    };
    let back: EwQuantile = rmp_serde::from_slice(&rmp_serde::to_vec_named(&q).unwrap()).unwrap();
    assert_eq!(back, q);
    assert!(back.holds_the_heavier() && has(&q) && q.has_shape());
    assert!(q.cleared().holds_the_heavier());
    q.band = None;
    assert!(!q.has_shape());
    let mut q = sketch(true);
    q.hold_the_heavier(false);
    assert!(!q.holds_the_heavier() && !has(&q));
    let mut free = EwQuantile::new(&[0.5]).unwrap();
    free.hold_the_heavier(true);
    assert!(!free.holds_the_heavier());
}
