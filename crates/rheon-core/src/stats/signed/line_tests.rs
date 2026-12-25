//! The sketch's buckets read as one line, checked position by position.
//!
//! The order is [`SignedPos`]'s: the negative magnitudes from the largest
//! down, then zero, then the positive magnitudes from the smallest up, so
//! that the line runs from the least value to the greatest. A step goes to
//! the neighbouring bucket, whether or not it holds weight; a step to the
//! next or the last `nz` bucket passes over those that hold none. Zero is
//! one bucket of the line, held or not, and each half runs from its lowest
//! bucket held to its highest.

use super::*;

/// The magnitude a bucket stands for: with 32 buckets an octave, bucket `r`
/// of octave `e` covers `2^e·[1 + r/32, 1 + (r+1)/32)` and stands for the
/// harmonic mean of its two edges, `2·lo·hi/(lo + hi)`.
fn stands_for(k: i32) -> f64 {
    let (e, r) = (k.div_euclid(32), k.rem_euclid(32));
    let two = 2f64.powi(e);
    let lo = two * (1.0 + f64::from(r) / 32.0);
    let hi = two * (1.0 + f64::from(r + 1) / 32.0);
    2.0 * lo * hi / (lo + hi)
}

/// A half holding the weights `held` at their buckets, and 0 between them.
fn half(held: &[(i32, f64)]) -> Side32 {
    let mut side = Side32::new(false);
    let (Some(lo), Some(hi)) = (
        held.iter().map(|h| h.0).min(),
        held.iter().map(|h| h.0).max(),
    ) else {
        return side;
    };
    side.lo = lo;
    side.buckets = vec![0.0; (hi - lo + 1) as usize];
    for &(k, w) in held {
        side.buckets[(k - lo) as usize] = w;
        side.total += w;
    }
    side.at = Some(lo);
    side
}

/// The line the definition gives for these buckets: each position, the value
/// it stands for and its weight, from the least value to the greatest.
fn defined(neg: &[(i32, f64)], zero: f64, pos: &[(i32, f64)]) -> Vec<(SignedPos, f64, f64)> {
    let span = |held: &[(i32, f64)]| {
        let lo = held.iter().map(|h| h.0).min();
        let hi = held.iter().map(|h| h.0).max();
        match (lo, hi) {
            (Some(lo), Some(hi)) => (lo..=hi).collect::<Vec<_>>(),
            _ => Vec::new(),
        }
    };
    let weight = |held: &[(i32, f64)], k: i32| {
        held.iter()
            .find(|h| h.0 == k)
            .map_or(0.0, |&(_, weight)| weight)
    };
    let mut line: Vec<_> = span(neg)
        .into_iter()
        .rev()
        .map(|k| (SignedPos::Neg(k), -stands_for(k), weight(neg, k)))
        .collect();
    line.push((SignedPos::Zero, 0.0, zero));
    line.extend(
        span(pos)
            .into_iter()
            .map(|k| (SignedPos::Pos(k), stands_for(k), weight(pos, k))),
    );
    line
}

/// Buckets as `(index, weight)`, each half's lowest index not 0, on either
/// side of the octave of 1, so that a bucket's place in the half is not its
/// index; a gap between the held buckets of each half.
const NEG: [(i32, f64); 3] = [(16, 2.0), (19, 1.0), (64, 4.0)];
const POS: [(i32, f64); 3] = [(-32, 3.0), (-30, 5.0), (32, 6.0)];

#[test]
fn a_step_along_the_line_goes_to_the_neighbouring_value_and_weight() {
    let none: &[(i32, f64)] = &[];
    for (neg, zero, pos) in [
        (&NEG[..], 7.0, &POS[..]),
        (&NEG[..], 0.0, &POS[..]),
        (&NEG[..], 7.0, none),
        (none, 7.0, &POS[..]),
        (none, 7.0, none),
        (&NEG[..], 0.0, none),
        (none, 0.0, &POS[..]),
    ] {
        let case = format!("neg {neg:?}, zero {zero}, pos {pos:?}");
        let mut q = SignedEwQuantile::bounded(IQR_BAND_OCTAVES).unwrap();
        q.neg = half(neg);
        q.pos = half(pos);
        q.zero = zero;
        assert!(q.has_shape(), "{case}");
        let line = defined(neg, zero, pos);

        // Every step is checked before any run of steps, so that a step that
        // goes nowhere fails here rather than running for ever below.
        for (i, &(at, value, weight)) in line.iter().enumerate() {
            assert_eq!(q.weight_at(at), weight, "{case}: weight at {at:?}");
            let got = q.value_at(at);
            assert!(
                (got - value).abs() <= 4.0 * f64::EPSILON * value.abs(),
                "{case}: value at {at:?} is {got}, not {value}"
            );
            let up = line.get(i + 1).map(|b| b.0);
            let down = i.checked_sub(1).map(|j| line[j].0);
            assert_eq!(q.next(at), up, "{case}: after {at:?}");
            assert_eq!(q.prev(at), down, "{case}: before {at:?}");
        }
        for (i, &(at, ..)) in line.iter().enumerate() {
            let held = |b: &&(SignedPos, f64, f64)| b.2 > 0.0;
            let up = line[i + 1..].iter().find(held).map(|b| b.0);
            let down = line[..i].iter().rev().find(held).map(|b| b.0);
            assert_eq!(q.next_nz(at), up, "{case}: the next held after {at:?}");
            assert_eq!(q.prev_nz(at), down, "{case}: the last held before {at:?}");
        }
    }
}
