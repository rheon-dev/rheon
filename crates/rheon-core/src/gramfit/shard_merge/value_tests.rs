//! The accumulator's powers of two and the audit's Cholesky factor.

use super::*;

/// `2^e` exactly over the doubles' range, subnormals included, and infinite
/// above it.
#[test]
fn a_power_of_two_is_exact_over_the_range_and_infinite_above() {
    for e in [
        -1074i64, -1073, -1030, -1023, -1022, -1021, -1, 0, 1, 52, 1022, 1023,
    ] {
        assert_eq!(pow2(e), 2f64.powf(e as f64), "{e}");
    }
    assert_eq!(pow2(1024), f64::INFINITY);
    assert_eq!(pow2(5000), f64::INFINITY);
}

/// `L Lᵀ = A` with `L` lower triangular and its upper part zeroed; a pivot
/// that is not positive or not finite is refused.
#[test]
fn a_cholesky_factors_a_positive_definite_matrix_and_refuses_the_rest() {
    let l = [2.0, 0.0, 0.0, 1.0, 3.0, 0.0, -1.0, 0.5, 4.0];
    let mut a = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            a[i * 3 + j] = (0..3).map(|p| l[i * 3 + p] * l[j * 3 + p]).sum();
        }
    }
    assert!(cholesky_lower_in_place(&mut a, 3));
    for (got, want) in a.iter().zip(&l) {
        assert!((got - want).abs() <= 1e-14, "{a:?}");
    }
    for bad in [
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 1.0],
        [f64::INFINITY, 0.0, 0.0, 1.0],
        [f64::NAN, 0.0, 0.0, 1.0],
    ] {
        let mut m = bad;
        assert!(!cholesky_lower_in_place(&mut m, 2), "{bad:?}");
    }
}

/// Exact arithmetic for the sums below: 2,200 bits hold every sum of doubles
/// over their whole range with room to spare.
type Big = dashu_float::FBig<dashu_float::round::mode::HalfEven>;

fn big(x: f64) -> Big {
    Big::try_from(x)
        .expect("a finite input")
        .with_precision(2200)
        .value()
}

fn zero() -> Big {
    Big::ZERO.with_precision(2200).value()
}

fn total(values: &[f64]) -> Big {
    values.iter().fold(zero(), |s, &v| s + big(v))
}

/// A double of any sign with an exponent in `-span..=span`.
fn wide(g: &mut crate::SplitMix64, span: i64) -> f64 {
    let m = 1.0 + g.uniform();
    let e = (g.next_u64() % (2 * span as u64 + 1)) as i64 - span;
    let s = if g.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
    s * m * 2f64.powf(e as f64)
}

#[test]
fn a_two_product_is_the_rounded_product_and_its_exact_error() {
    let mut g = crate::SplitMix64::new(1);
    let mut pairs: Vec<(f64, f64)> = (0..400)
        .map(|_| (wide(&mut g, 60), wide(&mut g, 60)))
        .collect();
    // Past the splitter's threshold on either side, and both.
    for big_one in [1.0e150, 1.5e150, 3.3e200, 9.9e299] {
        pairs.push((big_one, 1.234_567_890_123_456_7));
        pairs.push((-0.987_654_321_098_765_4, big_one));
        pairs.push((big_one, big_one / 1.0e160));
    }
    pairs.push((7.7e151, -6.6e151));
    // Past `2^996`, where splitting without scaling down overflows, on
    // either side.
    for huge in [1.5e300, 9.876_543_21e305, 1.7e308] {
        pairs.push((huge, 0.123_456_789_012_345_6));
        pairs.push((-1.000_000_123_456e-9, huge));
    }
    pairs.retain(|&(a, b)| (a * b).is_finite());
    assert!(pairs.len() > 400);
    for (a, b) in pairs {
        let (hi, lo) = two_prod(a, b);
        assert_eq!(hi, a * b, "{a} {b}");
        assert_eq!(
            total(&[hi, lo]),
            big(a) * big(b),
            "{a:e} {b:e}: {hi:e} {lo:e}"
        );
    }
    assert_eq!(two_prod(0.0, 5.0), (0.0, 0.0));
    assert_eq!(two_prod(1e200, 1e200), (f64::INFINITY, 0.0));
    assert_eq!(two_prod(1e-200, 1e-200), (0.0, 0.0));
}

#[test]
fn a_two_sum_is_the_rounded_sum_and_its_exact_error() {
    let mut g = crate::SplitMix64::new(2);
    for _ in 0..400 {
        let (a, b) = (wide(&mut g, 80), wide(&mut g, 80));
        let (s, e) = two_sum(a, b);
        assert_eq!(s, a + b);
        assert_eq!(total(&[s, e]), total(&[a, b]), "{a:e} {b:e}");
    }
}

#[test]
fn an_expansion_reads_as_its_top_two_parts() {
    let mut e = Expansion::new();
    assert_eq!(exp_pair(&e), (0.0, 0.0));
    e.add(3.0);
    assert_eq!(exp_pair(&e), (3.0, 0.0));
    e.add(2f64.powi(-60));
    e.add(2f64.powi(-120));
    assert_eq!(exp_pair(&e), (3.0, 2f64.powi(-60)));
    // A product enters with its error.
    let mut e = Expansion::new();
    let (a, b) = (1.0 + 2f64.powi(-30), 1.0 + 2f64.powi(-31));
    exp_add_prod(&mut e, a, b);
    assert_eq!(total(e.parts()), big(a) * big(b));
    exp_add_prod(&mut e, 0.0, 5.0);
    assert_eq!(total(e.parts()), big(a) * big(b));
    let mut p = Expansion::new();
    let (x, y) = ((3.0, 2f64.powi(-55)), (5.0, -2f64.powi(-52)));
    exp_add_pair_prod(&mut p, x, y);
    assert_eq!(total(p.parts()), total(&[x.0, x.1]) * total(&[y.0, y.1]));
}

/// The relative distance of a `(hi, lo)` pair from an exact value.
fn off(got: (f64, f64), want: &Big) -> f64 {
    let d = total(&[got.0, got.1]) - want.clone();
    (d.to_f64().value() / want.clone().to_f64().value()).abs()
}

#[test]
fn a_pair_divided_is_the_quotient_to_the_pairs_precision() {
    let mut g = crate::SplitMix64::new(3);
    for _ in 0..200 {
        let hi = wide(&mut g, 40);
        let lo = hi * f64::EPSILON * 0.25 * (g.uniform() - 0.5);
        let d = wide(&mut g, 20).abs();
        let want = total(&[hi, lo]) / big(d);
        let got = div_pair_f64((hi, lo), d);
        assert!(off(got, &want) <= 2f64.powi(-100), "{hi} {lo} {d}: {got:?}");
    }
    assert_eq!(div_pair_f64((1.0, 0.0), 0.0), (0.0, 0.0));
    assert_eq!(div_pair_f64((0.0, 0.0), 3.0), (0.0, 0.0));
    assert_eq!(div_pair_f64((0.0, 3.0), 2.0), (1.5, 0.0));
    assert_eq!(div_pair_f64((6.0, 0.0), 3.0), (2.0, 0.0));
}

#[test]
fn a_difference_of_pairs_is_their_difference() {
    let mut g = crate::SplitMix64::new(4);
    for _ in 0..200 {
        let m = 1.0e8 + wide(&mut g, 2);
        let n = 1.0e8 + wide(&mut g, 2);
        let pair = |g: &mut crate::SplitMix64, h: f64| h * f64::EPSILON * 0.4 * (g.uniform() - 0.5);
        let (ml, nl) = (pair(&mut g, m), pair(&mut g, n));
        let got = diff_pair(m, ml, n, nl);
        let want = total(&[m, ml]) - total(&[n, nl]);
        let d = (total(&[got.0, got.1]) - want.clone()).to_f64().value();
        assert!(d.abs() <= 2f64.powi(-100) * m.abs(), "{m} {n}: {d}");
    }
}

#[test]
fn exact_sums_keep_what_cancels() {
    assert_eq!(exact_sum(&[1e16, 1.0, -1e16]), 1.0);
    assert_eq!(exact_sum(&[]), 0.0);
    assert_eq!(
        exact_sum_pair(&[(1e16, 1.0), (-1e16, 2f64.powi(-60))]),
        (1.0, 2f64.powi(-60))
    );
    assert_eq!(exact_sum_pair(&[(2.0, 0.0), (3.0, 0.0)]), (5.0, 0.0));
}

/// The weighted mean of shards at a large offset is exact to the pair's
/// precision, the same bits in any order, and shards of no weight are not
/// read.
#[test]
fn a_weighted_mean_of_shards_is_exact_at_an_offset() {
    let mut g = crate::SplitMix64::new(5);
    let shards: Vec<(f64, f64, f64)> = (0..9)
        .map(|i| {
            let m = 1.0e8 + wide(&mut g, 1);
            let w = if i == 4 {
                0.0
            } else {
                1.0 + g.uniform() * 100.0
            };
            (w, m, m * f64::EPSILON * 0.3 * (g.uniform() - 0.5))
        })
        .collect();
    let live: Vec<_> = shards.iter().filter(|s| s.0 > 0.0).collect();
    let w = live.iter().fold(zero(), |s, x| s + big(x.0));
    let num = live
        .iter()
        .fold(zero(), |s, x| s + big(x.0) * total(&[x.1, x.2]));
    let want = num / w.clone();
    let (tw, hi, lo) = exact_weighted_mean(&shards);
    assert_eq!(tw, w.to_f64().value());
    // The total weight is a double, so the deviation from the anchor, a few
    // units, is divided by it to a part in 2^53.
    let d = (total(&[hi, lo]) - want).to_f64().value();
    assert!(d.abs() <= 1e-15, "{hi} {lo} {d:e}");
    let mut turned = shards.clone();
    turned.reverse();
    turned.rotate_left(3);
    assert_eq!(exact_weighted_mean(&turned), (tw, hi, lo));
    // A shard of no weight, or no shard, gives nothing.
    assert_eq!(exact_weighted_mean(&[(0.0, 3.0, 0.0)]), (0.0, 0.0, 0.0));
    assert_eq!(exact_weighted_mean(&[]), (0.0, 0.0, 0.0));
}

/// `Σ w (c + d_i d_j) / W` over the shards, the deviations pairs.
#[test]
fn a_pooled_comoment_is_the_weighted_sum_of_within_and_between() {
    let terms = [
        (3.0, 2.0, (1.0, 2f64.powi(-56)), (-2.0, 0.0)),
        (0.0, 1e9, (1.0, 0.0), (1.0, 0.0)),
        (5.0, 0.25, (-0.5, 0.0), (4.0, 2f64.powi(-53))),
    ];
    let want = terms.iter().filter(|t| t.0 > 0.0).fold(zero(), |s, t| {
        s + big(t.0) * (big(t.1) + total(&[t.2.0, t.2.1]) * total(&[t.3.0, t.3.1]))
    }) / big(8.0);
    let got = exact_comoment_pairs(8.0, terms.into_iter());
    assert!((got - want.to_f64().value()).abs() <= 1e-15, "{got}");
    assert_eq!(exact_comoment_pairs(0.0, terms.into_iter()), 0.0);
    assert_eq!(exact_comoment_pairs(-1.0, terms.into_iter()), 0.0);
}

/// Values over the whole range of the doubles, with signs, subnormals and
/// sums that carry across words.
fn spread(seed: u64, n: usize) -> Vec<f64> {
    let mut g = crate::SplitMix64::new(seed);
    let mut v: Vec<f64> = (0..n).map(|_| wide(&mut g, 1000)).collect();
    v.extend([f64::MIN_POSITIVE, -5e-324, 3.0 * 5e-324]);
    v.extend([
        -f64::MIN_POSITIVE / 3.0,
        1.0,
        -1.0,
        2f64.powi(63),
        2f64.powi(64) - 1.0,
    ]);
    v
}

/// The accumulator holds every sum exactly: added one at a time, merged in
/// parts, split into its components, and rounded once.
#[test]
fn an_accumulator_holds_the_exact_sum() {
    for (seed, n) in [(1, 1), (2, 3), (3, 40), (4, 200)] {
        let v = spread(seed, n);
        let mut acc = SuperAcc::new();
        for &x in &v {
            acc.add_f64(x);
        }
        let exact = total(&v);
        // The parts are doubles whose exact sum is the value.
        let parts = acc.components();
        assert!(parts.iter().all(|p| p.is_finite()), "seed {seed}");
        assert_eq!(total(&parts), exact, "seed {seed}");
        assert_eq!(acc.to_f64(), exact.to_f64().value(), "seed {seed}");
        // Merged in two parts, either way round.
        let (mut a, mut b) = (SuperAcc::new(), SuperAcc::new());
        for (i, &x) in v.iter().enumerate() {
            if i % 3 == 0 {
                a.add_f64(x);
            } else {
                b.add_f64(x);
            }
        }
        assert_eq!(a.merge(&b), acc);
        assert_eq!(b.merge(&a), acc);
        // Negated, it is zero.
        for &x in &v {
            acc.add_f64(-x);
        }
        assert!(acc.is_zero());
        assert_eq!(acc.to_f64(), 0.0);
        assert!(acc.components().is_empty());
    }
    let mut acc = SuperAcc::new();
    assert!(acc.is_zero());
    for bad in [0.0, f64::INFINITY, f64::NAN] {
        acc.add_f64(bad);
        assert!(acc.is_zero());
    }
    acc.add_f64(1.0);
    assert!(!acc.is_zero());
}

/// Rounding to the nearest double, ties to even, once over the exact sum.
#[test]
fn an_accumulator_rounds_ties_to_even_once() {
    let sum = |v: &[f64]| {
        let mut acc = SuperAcc::new();
        for &x in v {
            acc.add_f64(x);
        }
        acc.to_f64()
    };
    let (half, ulp) = (2f64.powi(-53), 2f64.powi(-52));
    assert_eq!(sum(&[1.0, half]), 1.0);
    assert_eq!(sum(&[1.0, ulp, half]), 1.0 + 2.0 * ulp);
    assert_eq!(sum(&[1.0, half, 5e-324]), 1.0 + ulp);
    assert_eq!(sum(&[-1.0, -half]), -1.0);
    assert_eq!(sum(&[-1.0, -half, -5e-324]), -1.0 - ulp);
    assert_eq!(sum(&[1.0, half, -5e-324]), 1.0);
    // Past the largest double it is infinite.
    assert_eq!(sum(&[f64::MAX, f64::MAX]), f64::INFINITY);
    assert_eq!(sum(&[-f64::MAX, -f64::MAX]), f64::NEG_INFINITY);
    // Subnormal sums are exact.
    assert_eq!(sum(&[5e-324, 5e-324, 5e-324]), 1.5e-323);
    assert_eq!(
        sum(&[f64::MIN_POSITIVE, -5e-324]),
        f64::MIN_POSITIVE - 5e-324
    );
}

#[test]
fn only_a_half_life_of_plus_infinity_or_a_lambda_of_one_is_undecayed() {
    assert!(is_undecayed(Decay::Halflife(f64::INFINITY)));
    assert!(is_undecayed(Decay::Lam(1.0)));
    for d in [
        Decay::Halflife(f64::NEG_INFINITY),
        Decay::Halflife(5.0),
        Decay::Lam(0.5),
    ] {
        assert!(!is_undecayed(d), "{d:?}");
    }
}

/// A shard of no weight is not the anchor, whatever its mean.
#[test]
fn a_weightless_shard_is_not_the_means_anchor() {
    let shards = [(2.0, 5.0, 0.0), (6.0, 9.0, 0.0)];
    let want = exact_weighted_mean(&shards);
    assert_eq!(want, (8.0, 8.0, 0.0));
    for m in [-1e300, f64::NAN, f64::NEG_INFINITY] {
        let mut with = vec![(0.0, m, 0.0)];
        with.extend(shards);
        assert_eq!(exact_weighted_mean(&with), want, "{m}");
    }
}

/// What a mean's low parts and the quotient's carry is kept: `(1 + 2^-60)/2`
/// and `2/3` to the pair's precision.
#[test]
fn a_weighted_mean_keeps_its_low_parts() {
    let eps = 2f64.powi(-60);
    assert_eq!(
        exact_weighted_mean(&[(1.0, 0.0, 0.0), (1.0, 1.0, eps)]),
        (2.0, 0.5, eps / 2.0)
    );
    let (w, hi, lo) = exact_weighted_mean(&[(1.0, 0.0, 0.0), (2.0, 1.0, 0.0)]);
    assert_eq!((w, hi), (3.0, 2.0 / 3.0));
    assert!(
        off((hi, lo), &(big(2.0) / big(3.0))) <= 2f64.powi(-100),
        "{lo:e}"
    );
}

/// A difference whose high parts' error cancels the low parts' difference
/// still has that difference's own error: `1 + 2^-120`.
#[test]
fn a_difference_of_pairs_keeps_what_the_low_parts_leave() {
    let (e, f) = (2f64.powi(-60), 2f64.powi(-120));
    assert_eq!(diff_pair(1.0, -e, -e, -f), (1.0, f));
}

/// A product enters exactly, its error beside it; a zero factor adds
/// nothing.
#[test]
fn a_product_enters_the_accumulator_exactly() {
    let (a, b) = (1.0 + 2f64.powi(-30), 1.0 + 2f64.powi(-31));
    let mut acc = SuperAcc::new();
    for (x, y) in [(0.0, 3.0), (3.0, 0.0), (0.0, f64::MAX)] {
        acc.add_prod(x, y);
        assert!(acc.is_zero());
    }
    acc.add_prod(a, b);
    assert_eq!(total(&acc.components()), big(a) * big(b));
    acc.add_prod(-a, b);
    assert!(acc.is_zero());
}

/// A sum past the largest double, its top word in use, keeps its sign and
/// reads as infinite.
#[test]
fn a_sum_past_the_largest_double_keeps_its_sign() {
    for x in [f64::MAX, -f64::MAX] {
        let mut acc = SuperAcc::new();
        for _ in 0..(1 << 15) {
            acc.add_f64(x);
        }
        assert_eq!(acc.to_f64(), f64::INFINITY.copysign(x));
        let parts = acc.components();
        assert!(
            !parts.is_empty() && parts.iter().all(|p| *p * x > 0.0),
            "{x:e}"
        );
    }
}

/// The rounding at each edge of the accumulator: negative and subnormal
/// sums, a leading bit at the top of a word, a sticky bit in the rounding
/// word, and sums past every word of the mantissa.
#[test]
fn an_accumulator_rounds_at_the_edges_of_its_words() {
    let acc = |v: &[f64]| {
        let mut a = SuperAcc::new();
        for &x in v {
            a.add_f64(x);
        }
        a
    };
    for v in [
        vec![-5e-324],
        vec![-1.5e-320, -5e-324],
        vec![-f64::MIN_POSITIVE],
        vec![f64::MIN_POSITIVE],
        vec![f64::MIN_POSITIVE, 5e-324],
        vec![4.0],
        vec![-4.0],
        vec![4.0, 2f64.powi(-60)],
        vec![2f64.powi(66)],
        vec![-(2f64.powi(66)), 1.0],
        vec![-1.0, -(2f64.powi(-60))],
    ] {
        assert_eq!(acc(&v).to_f64(), total(&v).to_f64().value(), "{v:?}");
        assert_eq!(total(&acc(&v).components()), total(&v), "{v:?}");
    }
    // A tie broken by a bit beside it in the same word.
    let tie = [1.0, 2f64.powi(-53), 2f64.powi(-60)];
    assert_eq!(acc(&tie).to_f64(), 1.0 + f64::EPSILON);
    // Doubled far past the largest double: the top words are read.
    let mut a = acc(&[f64::MAX]);
    for _ in 0..70 {
        let b = a;
        a.merge_assign(&b);
    }
    assert_eq!(a.to_f64(), f64::INFINITY);
    assert!(a.components().iter().all(|p| *p > 0.0));
}
