//! The shortest calibration window a coverage takes: against the condition it
//! is defined by, in integers, and against what the calibrator serves.

use super::NormalizedConformal;

fn need(coverage: f64) -> usize {
    NormalizedConformal::min_window_for_coverage(coverage).unwrap()
}

/// The first `w` with `p (w + 1) <= whole w`, for the coverage `p / whole`.
fn is_first(p: u64, whole: u64, w: usize) {
    let (p, whole, w) = (u128::from(p), u128::from(whole), w as u128);
    let holds = |w: u128| p * (w + 1) <= whole * w;
    assert!(w >= 1 && holds(w), "{p}/{whole}: {w} is short");
    assert!(w == 1 || !holds(w - 1), "{p}/{whole}: {w} is long");
}

/// A coverage written as a decimal takes the window that decimal does, whether
/// the double nearest it is above it (0.8, 0.9) or under: every one of four
/// digits, and random ones of up to seven.
#[test]
fn a_decimal_coverage_takes_its_own_window() {
    for p in 1..10_000u64 {
        is_first(p, 10_000, need(p as f64 / 1e4));
    }
    let mut s = 7u64;
    for _ in 0..20_000 {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let whole = 10u64.pow(5 + (s >> 40) as u32 % 3);
        let p = whole - 1 - (s >> 8) % 10u64.pow(1 + (s >> 50) as u32 % 5);
        is_first(p, whole, need(p as f64 / whole as f64));
    }
}

/// The coverage a window of `w` rows just identifies, `w/(w + 1)`, takes `w`
/// rows, written so or as `1 - 1/(w + 1)`, which may round a double higher, up
/// to where the next window's coverage is the same double or the one beside it.
#[test]
fn the_coverage_a_window_just_identifies_takes_that_window() {
    let last = (1usize << 26) - 1;
    for w in (1..20_000).chain((0..2000).map(|i| last - 1 - i * 33_333)) {
        let rows = w as f64;
        assert_eq!(need(rows / (rows + 1.0)), w);
        assert_eq!(need(1.0 - 1.0 / (rows + 1.0)), w, "1 - 1/{}", w + 1);
        assert!(need((rows / (rows + 1.0)) + 4.0 * f64::EPSILON) > w);
    }
}

/// Past `2^26` rows the window is the double's own, in its bits, and at once:
/// a step a row over the rounding was a row short at `1 - 1e-8`, 9,537 at
/// `1 - 1e-10`, and from `1 - 1e-12` on did not end in any useful time.
#[test]
fn a_coverage_very_near_one_takes_what_its_double_does() {
    assert_eq!(need(1.0 - 1e-8), 99_999_999);
    let one = 1u64 << 53;
    // The last coverages under 1, and then ones 1% further from it each.
    let mut below = 1u64;
    while below < one >> 27 {
        let m = one - below;
        is_first(m, one, need(m as f64 / one as f64));
        below += 1 + below / 100;
    }
    assert_eq!(need(1.0f64.next_down()) as u64, one - 1);
}

/// The ends: half and under take one row, the next double over half two, and
/// what is no share of the rows none.
#[test]
fn the_ends_of_the_range() {
    for coverage in [f64::MIN_POSITIVE, 5e-324, 1e-9, 0.3, 0.5] {
        assert_eq!(need(coverage), 1, "{coverage}");
    }
    assert_eq!(need(0.5 + 4.0 * f64::EPSILON), 2);
    for coverage in [
        0.0,
        -0.0,
        -0.5,
        1.0,
        1.0f64.next_up(),
        f64::INFINITY,
        f64::NAN,
    ] {
        assert_eq!(NormalizedConformal::min_window_for_coverage(coverage), None);
    }
}

/// The calibrator serves an interval from that many scores and from none
/// fewer, so a window of the length asked for is one that comes to serve.
#[test]
fn the_calibrator_serves_from_that_many_scores_on() {
    for coverage in [
        0.3,
        0.5,
        0.6,
        1.0 - 1.0 / 3.0,
        0.75,
        0.8,
        0.9,
        0.95,
        0.99,
        0.999,
    ] {
        let w = need(coverage);
        let mut held = NormalizedConformal::new(w);
        for n in 1..=w {
            held.push(n as f64, 1.0);
            assert_eq!(
                held.quantile(coverage).is_some(),
                n == w,
                "{coverage}, {n} of {w}"
            );
        }
    }
}
