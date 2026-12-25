//! The shortest calibration window a coverage takes: against the condition the
//! calibrator serves by, against the coverage as written, in integers, and
//! against the calibrator itself.

use super::NormalizedConformal;

fn need(coverage: f64) -> usize {
    NormalizedConformal::min_window_for_coverage(coverage).unwrap()
}

/// `need`'s window serves `coverage` and one a row shorter does not, by the
/// condition itself in doubles.
fn serves_from(coverage: f64) -> usize {
    let w = need(coverage);
    let n = w as f64;
    assert!(coverage * (n + 1.0) <= n, "{coverage:e}: {w} is short");
    assert!(
        w == 1 || coverage * n > n - 1.0,
        "{coverage:e}: {w} is long"
    );
    w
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
        is_first(p, 10_000, serves_from(p as f64 / 1e4));
    }
    let mut s = 7u64;
    for _ in 0..20_000 {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let whole = 10u64.pow(5 + (s >> 40) as u32 % 3);
        let p = whole - 1 - (s >> 8) % 10u64.pow(1 + (s >> 50) as u32 % 5);
        is_first(p, whole, serves_from(p as f64 / whole as f64));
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
        assert_eq!(serves_from(rows / (rows + 1.0)), w);
        assert_eq!(serves_from(1.0 - 1.0 / (rows + 1.0)), w, "1 - 1/{}", w + 1);
        assert!(need((rows / (rows + 1.0)) + 4.0 * f64::EPSILON) > w);
    }
}

/// Past `2^26` rows, where several windows' coverages share a double, the rule
/// is the same, and the answer comes at once: found a row at a time it took
/// 9,537 steps at `1 - 1e-10`, and at `1 - 1e-12` did not end in any useful
/// time. The windows 2.2.0 answered are the ones answered here.
#[test]
fn a_coverage_very_near_one_takes_what_serves_it() {
    assert_eq!(serves_from(1.0 - 1e-8), 99_999_998);
    assert_eq!(serves_from(1.0 - 1e-9), 999_999_968);
    assert_eq!(serves_from(1.0 - 1e-10), 9_999_989_635);
    let one = 1u64 << 53;
    // The last coverages under 1, and then ones 1% further from it each, down
    // to one half, and the doubles beside each power of two.
    let mut below = 1u64;
    while below < one / 2 {
        serves_from((one - below) as f64 / one as f64);
        below += 1 + below / 100;
    }
    for e in 1..53 {
        for below in (1u64 << e).saturating_sub(3)..=(1 << e) + 3 {
            if below > 0 && below < one {
                serves_from((one - below) as f64 / one as f64);
            }
        }
    }
    assert_eq!(serves_from(1.0f64.next_down()), 1 << 52);
}

/// Random coverages of every size of window serve from theirs.
#[test]
fn any_coverage_serves_from_its_window() {
    let mut s = 11u64;
    for i in 0..200_000u32 {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        serves_from(u);
        let near = 1.0 - u * 0.5f64.powi((i % 50) as i32);
        if near < 1.0 {
            serves_from(near);
        }
    }
}

/// The ends: half and under take one row, the next double over half two, and
/// what is no share of the rows none.
#[test]
fn the_ends_of_the_range() {
    for coverage in [f64::MIN_POSITIVE, 5e-324, 1e-9, 0.3, 0.5] {
        assert_eq!(need(coverage), 1, "{coverage}");
    }
    assert_eq!(serves_from(0.5 + 4.0 * f64::EPSILON), 2);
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
