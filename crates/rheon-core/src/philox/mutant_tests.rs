//! Tests added for mutants that survived `philox.rs`'s own.

use super::*;

/// numpy 2.5.2's `Generator(Philox(counter=[2**64 − 1, 3, 5, 33],
/// key=[11, 22])).random(4)`: its first block is this reader's at `j = 0`
/// (numpy increments its counter before it draws), and its doubles are the
/// words' top 53 bits, as [`u01`]'s are.
#[test]
fn a_uniform_draw_is_numpys() {
    let mut r = DrawStream::new(11, 22, 33).reader(LANE_ARF_POISSON, 5, 0);
    for want in [
        0.094_860_748_859_133_65,
        0.377_116_844_494_737_9,
        0.440_719_486_625_506_1,
        0.560_627_112_820_467_5,
    ] {
        assert_eq!(r.next_u01(), want);
    }
}

/// The same stream's `poisson(4.5, 16)`: below a rate of 10 numpy multiplies
/// uniforms until the product is at most `exp(−rate)`, as [`LaneReader`]
/// does up to 30. Draw by draw, so that a wrong draw fails before a loop
/// that would never end is entered.
#[test]
fn a_small_rate_poisson_draw_is_numpys() {
    let mut r = DrawStream::new(11, 22, 33).reader(LANE_ARF_POISSON, 5, 0);
    for (i, want) in [3, 8, 6, 4, 8, 6, 5, 3, 3, 3, 2, 9, 3, 6, 3, 5]
        .into_iter()
        .enumerate()
    {
        assert_eq!(r.next_poisson(4.5), want, "draw {i}");
    }
}

/// `Φ(z)`, from `libm`'s complementary error function.
fn phi(z: f64) -> f64 {
    0.5 * libm::erfc(-z * std::f64::consts::FRAC_1_SQRT_2)
}

/// A normal draw is the quantile of its word's open uniform: `Φ` of it is
/// that uniform, for the word function and for the reader alike.
#[test]
fn a_normal_draw_is_the_quantile_of_its_word() {
    let stream = DrawStream::new(3, 1, 4);
    let mut draws = stream.reader(LANE_POLICY_NORMAL, 1, 0);
    let mut words = stream.reader(LANE_POLICY_NORMAL, 1, 0);
    for _ in 0..64 {
        let w = words.next_word();
        let u = u01_open(w);
        for z in [draws.next_normal(), normal(w)] {
            assert!(
                (phi(z) - u).abs() <= 1e-13 * u,
                "u={u}: z={z}, Φ(z)={}",
                phi(z)
            );
        }
    }
}

/// A rate that is not positive and finite gives 0 and draws no word, so
/// what is drawn next does not depend on whether it was asked.
#[test]
fn a_refused_rate_leaves_the_stream_where_it_was() {
    let stream = DrawStream::new(8, 0, 2);
    let first = stream.reader(LANE_ARF_POISSON, 0, 0).next_word();
    for rate in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut r = stream.reader(LANE_ARF_POISSON, 0, 0);
        assert_eq!(r.next_exponential(rate), 0.0, "exponential at {rate}");
        assert_eq!(r.next_word(), first, "exponential drew at {rate}");
        let mut r = stream.reader(LANE_ARF_POISSON, 0, 0);
        assert_eq!(r.next_poisson(rate), 0, "Poisson at {rate}");
        assert_eq!(r.next_word(), first, "Poisson drew at {rate}");
    }
}

/// Up to `1e12` a Poisson draw is sampled; past it the rate itself is
/// returned. At `1e12` the standard deviation is `1e6`, so eight draws all
/// equal to the rate would not be a sample.
#[test]
fn only_a_rate_past_a_trillion_is_returned_as_the_draw() {
    let mut r = DrawStream::new(5, 5, 5).reader(LANE_ARF_POISSON, 0, 0);
    let at: Vec<u64> = (0..8).map(|_| r.next_poisson(1e12)).collect();
    assert!(at.iter().any(|&k| k != 1_000_000_000_000), "{at:?}");
    assert!(
        at.iter()
            .all(|&k| k.abs_diff(1_000_000_000_000) < 8_000_000),
        "{at:?}"
    );
    for _ in 0..8 {
        assert_eq!(r.next_poisson(1e15), 1_000_000_000_000_000);
    }
    assert_eq!(r.next_poisson(1e30), u64::MAX);
}

/// numpy 2.5.2's `Generator(Philox(counter=[2**64 − 1, 3, 5, 33],
/// key=[11, 22])).poisson(rate, 4000)`: its first block is this reader's at
/// `j = 0` (numpy increments its counter before it draws), and above a rate
/// of 10 numpy draws by the same PTRS (Hörmann 1993), two words a
/// candidate. The first eight draws and the total of the 4,000, which any
/// one changed acceptance moves.
#[test]
fn large_rate_poisson_draws_are_numpys() {
    let cases: [(f64, [u64; 8], u64); 3] = [
        (30.5, [22, 29, 33, 34, 36, 32, 30, 36], 122_030),
        (100.0, [84, 98, 104, 106, 111, 103, 100, 109], 399_932),
        (
            1000.0,
            [950, 995, 1014, 1018, 1033, 1009, 999, 1029],
            3_999_845,
        ),
    ];
    for (rate, head, total) in cases {
        let mut r = DrawStream::new(11, 22, 33).reader(LANE_ARF_POISSON, 5, 0);
        for want in head {
            assert_eq!(r.next_poisson(rate), want, "rate {rate}");
        }
        let rest: u64 = (8..4000).map(|_| r.next_poisson(rate)).sum();
        assert_eq!(head.iter().sum::<u64>() + rest, total, "rate {rate}");
    }
}

/// PTRS takes a candidate without its logarithms when `us >= 0.07` and
/// `v <= vr`, `vr = 0.9277 − 3.6224/(b − 2)`, `b = 0.931 + 2.53·√rate`
/// (Hörmann 1993). A squeeze that takes fewer leaves every draw as it was,
/// the full test accepting the same candidates, so it is counted: every
/// candidate of the stream inside the paper's squeeze is taken by it.
#[test]
fn the_squeeze_takes_every_candidate_inside_it() {
    let stream = DrawStream::new(11, 22, 33);
    for rate in [30.5, 100.0, 1000.0] {
        let mut r = stream.reader(LANE_ARF_POISSON, 5, 0);
        SQUEEZED.with(|c| c.set(0));
        for _ in 0..2000 {
            r.next_poisson(rate);
        }
        let taken = SQUEEZED.with(std::cell::Cell::get);
        // The candidates drawn: two words each, off the same stream.
        let words = (r.block_idx - 1) * 4 + r.pos as u64;
        let vr = 0.9277 - 3.6224 / (0.931 + 2.53 * f64::sqrt(rate) - 2.0);
        let mut again = stream.reader(LANE_ARF_POISSON, 5, 0);
        let inside = (0..words / 2)
            .filter(|_| {
                let u = again.next_u01() - 0.5;
                let v = again.next_u01_open();
                0.5 - u.abs() >= 0.07 && v <= vr
            })
            .count() as u64;
        assert!(inside > 1000, "rate {rate}: {inside}");
        assert_eq!(taken, inside, "rate {rate}");
    }
}

/// PTRS also rejects a candidate without its logarithms when `us < 0.013`
/// and `v > us` (Hörmann 1993): the same count for the other side, over the
/// candidates `k = ⌊(2a/us + b)·u + rate + 0.43⌋` that are not negative.
#[test]
fn the_squeeze_rejects_every_candidate_outside_the_hat() {
    let stream = DrawStream::new(11, 22, 33);
    for rate in [30.5, 100.0, 1000.0] {
        let mut r = stream.reader(LANE_ARF_POISSON, 5, 0);
        REJECTED.with(|c| c.set(0));
        for _ in 0..4000 {
            r.next_poisson(rate);
        }
        let taken = REJECTED.with(std::cell::Cell::get);
        let words = (r.block_idx - 1) * 4 + r.pos as u64;
        let b = 0.931 + 2.53 * f64::sqrt(rate);
        let a = -0.059 + 0.024_83 * b;
        let mut again = stream.reader(LANE_ARF_POISSON, 5, 0);
        let outside = (0..words / 2)
            .filter(|_| {
                let u = again.next_u01() - 0.5;
                let v = again.next_u01_open();
                let us = 0.5 - u.abs();
                let k = ((2.0 * a / us + b) * u + rate + 0.43).floor();
                k >= 0.0 && us < 0.013 && v > us
            })
            .count() as u64;
        assert!(outside > 50, "rate {rate}: {outside}");
        assert_eq!(taken, outside, "rate {rate}");
    }
}
