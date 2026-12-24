//! The band collapse: which end pair merges, from the definition. A pair of
//! adjacent buckets at an end of a store may merge where its mass lies
//! strictly outside the requested bands; the one farthest, by Bernoulli
//! divergence, from the nearest requested level goes; with none, the plain
//! collapse.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn map() -> Mapping {
    Mapping::new(0.02).unwrap()
}

/// A sketch with `neg` weights from the largest magnitude, `zero` weight and
/// `pos` weights from the smallest magnitude, one bucket each: in value order.
fn built(neg: &[f64], zero: f64, pos: &[f64]) -> DdSketch {
    let m = map();
    let mut d = DdSketch::default();
    for (i, &w) in neg.iter().enumerate() {
        let x = -(2f64.powi((neg.len() - i) as i32));
        d.add(&m, Slot::of(&m, x), w, false);
    }
    if zero > 0.0 {
        d.add(&m, Slot::Zero, zero, false);
    }
    for (i, &w) in pos.iter().enumerate() {
        d.add(&m, Slot::of(&m, 2f64.powi(i as i32)), w, false);
    }
    d
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum End {
    PosTop,
    PosBottom,
    NegFar,
    NegNear,
}

fn apply(d: &DdSketch, end: Option<End>) -> (DdSketch, bool) {
    let mut c = d.clone();
    let done = match end {
        // The store's highest keys: the positive store's largest values.
        Some(End::PosTop) => c.pos.collapse_highest(),
        Some(End::PosBottom) => c.pos.collapse_lowest(),
        // The negative store's highest keys are the most negative values.
        Some(End::NegFar) => c.neg.collapse_highest(),
        Some(End::NegNear) => c.neg.collapse_lowest(),
        None => c.collapse_once(),
    };
    (c, done)
}

fn kl(q: f64, p: f64) -> f64 {
    let term = |x: f64, y: f64| if x == 0.0 { 0.0 } else { x * (x / y).ln() };
    term(q, p) + term(1.0 - q, 1.0 - p)
}

/// The score of a pair holding the mass between fractions `a` and `b`, or
/// none where it is not strictly outside the bands.
fn score(a: f64, b: f64, bands: [f64; 4]) -> Option<f64> {
    let [lo_out, lo_in, hi_in, hi_out] = bands;
    if b < lo_out {
        return Some(kl(b, lo_out));
    }
    if a > hi_out {
        return Some(kl(a, hi_out));
    }
    if a > lo_in && b < hi_in {
        return Some(kl(a, lo_in).min(kl(b, hi_in)));
    }
    None
}

/// Every end the definition allows, with its score.
fn candidates(neg: &[f64], zero: f64, pos: &[f64], bands: [f64; 4]) -> Vec<(End, f64)> {
    let flat: Vec<f64> = neg
        .iter()
        .copied()
        .chain([zero])
        .chain(pos.iter().copied())
        .collect();
    let total: f64 = flat.iter().sum();
    let span = |first: usize| -> (f64, f64) {
        let below: f64 = flat[..first].iter().sum();
        (
            below / total,
            (below + flat[first] + flat[first + 1]) / total,
        )
    };
    let mut out = Vec::new();
    let mut add = |end: End, first: usize| {
        let (a, b) = span(first);
        if let Some(s) = score(a, b, bands) {
            out.push((end, s));
        }
    };
    if pos.len() >= 2 {
        add(End::PosTop, flat.len() - 2);
        add(End::PosBottom, neg.len() + 1);
    }
    if neg.len() >= 2 {
        add(End::NegFar, 0);
        add(End::NegNear, neg.len() - 2);
    }
    out
}

/// Over many sketches and bands, the collapse is the farthest allowed pair's,
/// or the plain one where none is allowed.
#[test]
fn the_pair_farthest_outside_the_bands_merges() {
    let mut s = 11u64;
    let mut chosen = [0usize; 5];
    for _ in 0..40_000 {
        let count = |s: &mut u64| (lcg(s) * 6.0) as usize;
        let weights = |s: &mut u64, n: usize| -> Vec<f64> {
            (0..n)
                .map(|_| {
                    let big = if lcg(s) < 0.15 { 30.0 } else { 1.0 };
                    big * (1.0 + (lcg(s) * 9.0).floor())
                })
                .collect()
        };
        let n = count(&mut s);
        let neg = weights(&mut s, n);
        let n = count(&mut s);
        let pos = weights(&mut s, n);
        let zero = if lcg(&mut s) < 0.5 {
            0.0
        } else {
            1.0 + (lcg(&mut s) * 30.0).floor()
        };
        let lo_out = 0.35 * lcg(&mut s);
        let lo_in = lo_out + (0.5 - lo_out) * lcg(&mut s);
        let hi_in = 1.0 - lo_out - (0.5 - lo_out) * lcg(&mut s);
        let hi_out = hi_in + (1.0 - hi_in) * lcg(&mut s);
        let bands = [lo_out, lo_in, hi_in, hi_out];
        let d = built(&neg, zero, &pos);
        let all = candidates(&neg, zero, &pos, bands);
        let top = all.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
        let best: Vec<End> = all
            .iter()
            .filter(|c| c.1 >= top - 1e-9 * top.abs())
            .map(|c| c.0)
            .collect();
        // A tie between two ends is held by the test of the tails below.
        if best.len() > 1 {
            continue;
        }
        let want = apply(&d, best.first().copied());
        let mut got = d.clone();
        let done = got.collapse_outside_band(bands[0], bands[1], bands[2], bands[3]);
        assert_eq!(
            (got, done),
            want,
            "{neg:?} {zero} {pos:?} {bands:?} {best:?}"
        );
        chosen[best.first().map_or(4, |&e| e as usize)] += 1;
    }
    assert!(chosen.iter().all(|&n| n > 200), "{chosen:?}");
}

/// A store's only two buckets in a tail are both its ends: the merge is the
/// tail's own, so the bound it leaves faces out and not to the centre.
#[test]
fn a_tail_of_two_buckets_merges_outward() {
    // Below: both negative buckets hold 2 of 17.
    let mut d = built(&[1.0, 1.0], 0.0, &[5.0, 5.0, 5.0]);
    let want = apply(&d, Some(End::NegFar)).0;
    assert!(d.collapse_outside_band(0.2, 0.0, 1.0, 1.0));
    assert_eq!(d, want);
    assert!(d.negative().ceiling().is_some() && d.negative().floor().is_none());
    // Above: both positive buckets, the mirror.
    let mut d = built(&[5.0, 5.0, 5.0], 0.0, &[1.0, 1.0]);
    let want = apply(&d, Some(End::PosTop)).0;
    assert!(d.collapse_outside_band(0.0, 0.0, 1.0, 0.8));
    assert_eq!(d, want);
    assert!(d.positive().ceiling().is_some() && d.positive().floor().is_none());
}

/// A pair ending exactly on a band's edge is inside it: not merged, so the
/// plain collapse runs, which here is another pair's; just past the edge it
/// is.
#[test]
fn a_pair_on_a_bands_edge_is_not_outside_it() {
    // The negative pair holds 2 of 8 from below.
    let d = built(&[1.0, 1.0], 0.0, &[2.0, 2.0, 2.0]);
    let mut at = d.clone();
    assert!(at.collapse_outside_band(0.25, 0.0, 1.0, 1.0));
    assert_eq!(at, apply(&d, None).0);
    assert_eq!(at, apply(&d, Some(End::PosBottom)).0);
    let mut past = d.clone();
    assert!(past.collapse_outside_band(0.26, 0.0, 1.0, 1.0));
    assert_eq!(past, apply(&d, Some(End::NegFar)).0);
    // The positive pair holds 2 of 8 from above.
    let d = built(&[2.0, 2.0, 2.0], 0.0, &[1.0, 1.0]);
    let mut at = d.clone();
    assert!(at.collapse_outside_band(0.0, 0.0, 1.0, 0.75));
    assert_eq!(at, apply(&d, None).0);
    assert_eq!(at, apply(&d, Some(End::NegNear)).0);
    let mut past = d.clone();
    assert!(past.collapse_outside_band(0.0, 0.0, 1.0, 0.74));
    assert_eq!(past, apply(&d, Some(End::PosTop)).0);
}

/// A level of 0 or 1 names no tail and no gap: the plain collapse.
#[test]
fn a_level_of_zero_or_one_names_no_band() {
    let plain = |d: &DdSketch, bands: [f64; 4]| {
        let mut c = d.clone();
        assert!(c.collapse_outside_band(bands[0], bands[1], bands[2], bands[3]));
        assert_eq!(c, apply(d, None).0, "{bands:?}");
    };
    // A lower outer level of 1 is no lower tail, though every pair lies below
    // it.
    plain(&built(&[1.0, 2.0, 3.0], 0.0, &[4.0]), [1.0, 0.0, 1.0, 1.0]);
    // An upper outer level of 0 is no upper tail.
    plain(&built(&[4.0], 0.0, &[1.0, 2.0, 3.0]), [0.0, 0.0, 1.0, 0.0]);
    // A lower inner level of 0 is no gap.
    plain(
        &built(&[1.0, 1.0, 1.0], 0.0, &[1.0, 1.0, 1.0]),
        [0.0, 0.0, 0.9, 1.0],
    );
    // Nor is an upper inner level of 1.
    plain(
        &built(&[1.0, 1.0, 1.0, 1.0], 0.0, &[1.0, 1.0, 1.0]),
        [0.0, 0.05, 1.0, 1.0],
    );
}

/// A total past the doubles has no fractions to weigh: the plain collapse.
#[test]
fn a_total_past_the_doubles_takes_the_plain_collapse() {
    let d = built(&[1.0, 1.0, 1.0], 0.0, &[1e308, 1e308]);
    let mut c = d.clone();
    assert!(c.collapse_outside_band(0.1, 0.2, 0.8, 0.9));
    assert_eq!(c, apply(&d, None).0);
}

/// With no pair to merge anywhere the collapse says so.
#[test]
fn a_sketch_with_no_pair_does_not_collapse() {
    for d in [
        DdSketch::default(),
        built(&[1.0], 2.0, &[3.0]),
        built(&[], 2.0, &[]),
    ] {
        let mut c = d.clone();
        assert!(!c.collapse_outside_band(0.1, 0.2, 0.8, 0.9));
        assert_eq!(c, d);
    }
}
