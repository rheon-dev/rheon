//! The exact shard merges: their arithmetic, the accumulator, and each
//! model's merge against all the rows.

use super::*;
use crate::audit::{CoMoments, Moments};
use crate::ddsketch::{DdSketch, Mapping};
use crate::isotonic::Isotonic;
use crate::marginal::Marginal;

/// `2^e` exactly over the doubles' range, subnormals included, and infinite
/// above it.
#[test]
fn a_power_of_two_is_exact_over_the_range_and_infinite_above() {
    for e in [
        -1074i64, -1073, -1030, -1023, -1022, -1021, -1, 0, 1, 52, 1022, 1023,
    ] {
        // Doubling and halving are exact down to the least subnormal.
        let step = if e < 0 { 0.5 } else { 2.0 };
        let want = (0..e.unsigned_abs()).fold(1.0, |x, _| x * step);
        assert_eq!(pow2(e), want, "{e}");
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
    // Past the doubles while the scaled factors' product is not.
    assert_eq!(two_prod(1e160, 1e160), (f64::INFINITY, 0.0));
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

/// The accumulator's sums for rows of any weight are the exact sums of the
/// weights, the squared weights, and the weighted values and products, and a
/// row whose weight is not a positive finite number adds nothing.
#[test]
fn a_gram_accumulator_holds_the_exact_weighted_sums() {
    let k = 3;
    let mut g = crate::SplitMix64::new(41);
    let mut rows: Vec<(Vec<f64>, f64)> = (0..60)
        .map(|_| {
            let x = (0..k).map(|_| wide(&mut g, 12)).collect();
            (x, 0.1 + wide(&mut g, 3).abs())
        })
        .collect();
    for i in 0..20 {
        rows[3 * i].1 = 1.0;
    }
    let mut acc = ExactGramAcc::new(k);
    assert_eq!(acc.state_bytes(), 272 * (2 + 3 + 6));
    assert_eq!(ExactGramAcc::new(1).state_bytes(), 272 * 4);
    for (x, w) in &rows {
        acc.update(x, *w);
    }
    let kept = acc.clone();
    let bad = vec![f64::INFINITY, f64::NAN, 1.0];
    for w in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        acc.update(&bad, w);
        assert_eq!(acc, kept, "weight {w}");
    }
    let exact =
        |f: &dyn Fn(&[f64]) -> Big| rows.iter().fold(zero(), |s, (x, w)| s + big(*w) * f(x));
    assert_eq!(total(&acc.w_sum.components()), exact(&|_| big(1.0)));
    let squares = rows.iter().fold(zero(), |s, (_, w)| s + big(*w) * big(*w));
    assert_eq!(total(&acc.q_sum.components()), squares);
    let mut idx = 0;
    for i in 0..k {
        assert_eq!(
            total(&acc.sx[i].components()),
            exact(&|x| big(x[i])),
            "x{i}"
        );
        for j in 0..=i {
            let want = exact(&|x| big(x[i]) * big(x[j]));
            assert_eq!(total(&acc.sxx[idx].components()), want, "x{i}x{j}");
            idx += 1;
        }
    }
    let w = exact(&|_| big(1.0));
    let cov = acc.to_ewcov();
    assert_eq!(cov.n_eff(), w.to_f64().value());
    for i in 0..k {
        let si = exact(&|x| big(x[i]));
        let mean = (si.clone() / w.clone()).to_f64().value();
        assert!(
            (cov.mean(i) - mean).abs() <= 1e-14 * mean.abs(),
            "mean {i}: {} {mean}",
            cov.mean(i)
        );
        for j in 0..=i {
            let sj = exact(&|x| big(x[j]));
            let sij = exact(&|x| big(x[i]) * big(x[j]));
            let want = ((w.clone() * sij - si.clone() * sj) / (w.clone() * w.clone()))
                .to_f64()
                .value();
            let got = cov.cov(i, j);
            assert!(
                (got - want).abs() <= 1e-14 * want.abs(),
                "{i}{j}: {got} {want}"
            );
        }
    }
}

/// The serialization bridge behind the merges carries tuples, tuple structs
/// and maps, and an error wrapped by a `Serialize` impl keeps its text.
#[test]
fn the_value_bridge_carries_tuples_maps_and_wrapped_errors() {
    use serde::Serialize;
    use serde::de::DeserializeOwned;
    use serde::ser::{Error, SerializeTupleVariant, Serializer};

    #[derive(Debug, PartialEq, Serialize, serde::Deserialize)]
    struct Pair(f64, u32);
    fn round<T: Serialize + DeserializeOwned>(v: &T) -> Result<T, String> {
        serde_val::convert::<T, T>(v)
    }
    let tuple = (7u8, -2.5f64, true);
    assert_eq!(round(&tuple), Ok(tuple));
    assert_eq!(round(&Pair(1.5, 9)), Ok(Pair(1.5, 9)));
    let map: std::collections::BTreeMap<String, i64> =
        [("a".to_owned(), 1), ("b".to_owned(), -2)].into();
    assert_eq!(round(&map), Ok(map.clone()));

    struct Wraps;
    impl Serialize for Wraps {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            match s.serialize_tuple_variant("E", 0, "V", 1) {
                Ok(t) => t.end(),
                Err(e) => Err(S::Error::custom(format!("outer: {e}"))),
            }
        }
    }
    let got = serde_val::convert::<Wraps, ()>(&Wraps).unwrap_err();
    assert!(
        got.starts_with("outer: shard_merge: tuple variants"),
        "{got}"
    );
}

/// One row of a multi-target Gram: the columns, the weight, and each
/// target's value where it has one.
type GramRow = ([f64; 4], f64, [Option<f64>; 3]);

/// A Gram of `rows`, by the definitions of its arrays.
fn gram_of(rows: &[GramRow]) -> OwnedGram {
    let (k, m) = (4, 3);
    let weight_sum: f64 = rows.iter().map(|r| r.1).sum();
    let mean_over = |part: &dyn Fn(&GramRow) -> Option<f64>| {
        let (mut s, mut w) = (0.0, 0.0);
        for r in rows {
            if let Some(v) = part(r) {
                s += r.1 * v;
                w += r.1;
            }
        }
        if w > 0.0 { s / w } else { 0.0 }
    };
    let means: Vec<f64> = (0..k).map(|i| mean_over(&|r| Some(r.0[i]))).collect();
    let mut comoments = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            comoments[i * k + j] = mean_over(&|r| Some((r.0[i] - means[i]) * (r.0[j] - means[j])));
        }
    }
    let mut g = OwnedGram {
        k,
        weight_sum,
        means: means.clone(),
        comoments,
        cross_moments: vec![0.0; m * k],
        means_by_target: vec![0.0; m * k],
        cross_centred: vec![0.0; m * k],
        target_weights: vec![0.0; m],
        target_means: vec![0.0; m],
        target_vars: vec![0.0; m],
        target_n_kish: vec![f64::NAN; m],
        within: None,
    };
    for t in 0..m {
        let here: Vec<f64> = rows
            .iter()
            .filter(|r| r.2[t].is_some())
            .map(|r| r.1)
            .collect();
        let w: f64 = here.iter().sum();
        g.target_weights[t] = w;
        if w == 0.0 {
            continue;
        }
        g.target_n_kish[t] = w * w / here.iter().map(|v| v * v).sum::<f64>();
        let y = mean_over(&|r| r.2[t]);
        g.target_means[t] = y;
        g.target_vars[t] = mean_over(&|r| r.2[t].map(|v| (v - y) * (v - y)));
        for i in 0..k {
            let mz = mean_over(&|r| r.2[t].map(|_| r.0[i]));
            g.means_by_target[t * k + i] = mz;
            g.cross_moments[t * k + i] = mean_over(&|r| r.2[t].map(|v| r.0[i] * v));
            g.cross_centred[t * k + i] = mean_over(&|r| r.2[t].map(|v| (r.0[i] - mz) * (v - y)));
        }
    }
    g
}

/// A roughly standard normal draw.
fn normal(g: &mut crate::SplitMix64) -> f64 {
    (0..12).map(|_| g.uniform()).sum::<f64>() - 6.0
}

/// Three shards of rows: a column of ones at index 2, one target on every
/// row, one missing from a whole shard, and one no shard has.
fn gram_shards() -> Vec<Vec<GramRow>> {
    let mut g = crate::SplitMix64::new(42);
    [30, 17, 25]
        .iter()
        .enumerate()
        .map(|(s, &n)| {
            (0..n)
                .map(|i| {
                    let x = [
                        normal(&mut g) + s as f64,
                        normal(&mut g) * 3.0,
                        1.0,
                        normal(&mut g) - 2.0,
                    ];
                    let w = 0.25 + g.uniform();
                    let y0 = x[0] - 0.5 * x[1] + normal(&mut g) + 1.0;
                    let y1 = x[3] + 2.0 * normal(&mut g) + 5.0;
                    let y1 = (s != 2 && i % 4 != 0).then_some(y1);
                    (x, w, [Some(y0), y1, None])
                })
                .collect()
        })
        .collect()
}

fn near(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-10 * (1.0 + want.abs()) || (got.is_nan() && want.is_nan()),
        "{what}: {got} {want}"
    );
}

/// Merged Grams are the Gram of all the rows: the columns chosen and their
/// order, each target's weight, mean, variance, cross terms and Kish size,
/// with the target means read from the intercept column's cross moments
/// where there is one, and zero moments for a target no part has rows of.
#[test]
fn merged_grams_are_the_gram_of_all_the_rows() {
    let shards = gram_shards();
    let all: Vec<GramRow> = shards.concat();
    let whole = gram_of(&all);
    let cols = [3usize, 0, 2];
    for icept in [None, Some(2)] {
        let mut parts: Vec<OwnedGram> = shards.iter().map(|r| gram_of(r)).collect();
        if icept.is_some() {
            for p in &mut parts {
                p.target_means = vec![999.0; 3];
            }
        }
        let refs: Vec<GramArrays<'_>> = parts.iter().map(OwnedGram::arrays).collect();
        let got = merge_grams(&refs, &cols, icept).unwrap();
        near(got.weight_sum, whole.weight_sum, "weight");
        let k = cols.len();
        for (a, &i) in cols.iter().enumerate() {
            near(got.means[a], whole.means[i], "mean");
            for (b, &j) in cols.iter().enumerate() {
                near(
                    got.comoments[a * k + b],
                    whole.comoments[i * 4 + j],
                    "comoment",
                );
            }
        }
        for t in 0..3 {
            near(
                got.target_weights[t],
                whole.target_weights[t],
                "target weight",
            );
            near(got.target_means[t], whole.target_means[t], "target mean");
            near(got.target_vars[t], whole.target_vars[t], "target var");
            near(got.target_n_kish[t], whole.target_n_kish[t], "kish");
            for (a, &i) in cols.iter().enumerate() {
                let (at, from) = (t * k + a, t * 4 + i);
                near(
                    got.means_by_target[at],
                    whole.means_by_target[from],
                    "by target",
                );
                near(got.cross_moments[at], whole.cross_moments[from], "cross");
                near(got.cross_centred[at], whole.cross_centred[from], "centred");
            }
        }
        assert!(got.target_n_kish[2].is_nan() && got.target_weights[2] == 0.0);
    }
}

/// A part that has weight for a target but no positive finite Kish size, or
/// one whose square weight over it underflows, leaves the merged size unknown.
#[test]
fn a_merged_kish_size_needs_every_parts_size() {
    let shards = gram_shards();
    let merged = |nk: f64, w: Option<f64>| {
        let mut parts: Vec<OwnedGram> = shards.iter().map(|r| gram_of(r)).collect();
        for p in &mut parts {
            if let Some(w) = w {
                p.target_weights[0] = w;
            }
        }
        parts[1].target_n_kish[0] = nk;
        if w.is_some() {
            parts[0].target_n_kish[0] = nk;
            parts[2].target_n_kish[0] = nk;
        }
        let refs: Vec<GramArrays<'_>> = parts.iter().map(OwnedGram::arrays).collect();
        merge_grams(&refs, &[0, 1], None).unwrap().target_n_kish[0]
    };
    assert!(merged(12.0, None) > 0.0);
    for nk in [0.0, -3.0, f64::INFINITY, f64::NAN] {
        assert!(merged(nk, None).is_nan(), "{nk}");
    }
    assert!(merged(1e308, Some(1e-10)).is_nan());
}

/// Merged ridge shards under a sum-scale ridge size a pseudo-row by the mean
/// weight of the rows of all shards that have the target, as one model over
/// those rows does, a shard without the target left out of its mean.
#[test]
fn merged_ridge_shards_size_the_prior_by_the_mean_weight_of_all_rows() {
    use crate::model::OnlineModel;
    let cfg = crate::ewridge::EwRidgeCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![0.5],
        feature_sets: Vec::new(),
        standardize: false,
        ridge_scale: true,
        coef_prior: None,
        long_half_life: None,
        session_shrink: None,
        solve_every: 1.0,
        max_rows_between_solves: 1,
        min_weight: 0.0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        gram_block_rows: 0,
        solve_share: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    };
    let mut g = crate::SplitMix64::new(43);
    let mut one = EwRidge::new(cfg.clone()).unwrap();
    let mut shards: Vec<EwRidge> = (0..3).map(|_| EwRidge::new(cfg.clone()).unwrap()).collect();
    let mut weights = [0.0; 2];
    let mut counts = [0.0; 2];
    for (s, shard) in shards.iter_mut().enumerate() {
        for _ in 0..25 {
            let x = [normal(&mut g), normal(&mut g) + s as f64];
            let w = 0.2 + 3.0 * g.uniform();
            let y0 = 1.0 + x[0] - x[1] + normal(&mut g);
            let y = [Some(y0), (s != 1).then(|| 2.0 * x[0] + normal(&mut g))];
            for t in 0..2 {
                if y[t].is_some() {
                    weights[t] += w;
                    counts[t] += 1.0;
                }
            }
            one.step(&x, &y, 1.0, w);
            shard.step(&x, &y, 1.0, w);
        }
    }
    let refs: Vec<&EwRidge> = shards.iter().collect();
    let got = merge_ewridges(&refs).unwrap();
    for t in 0..2 {
        let (w, m) = got.sum_unit_parts()[t];
        near(w, weights[t], "weight");
        near(m, weights[t] / counts[t], "mean weight");
    }
    let (a, b) = (got.coefficients().unwrap(), one.coefficients().unwrap());
    for (ta, tb) in a.iter().zip(b) {
        for (va, vb) in ta.iter().zip(tb) {
            near(*va, *vb, "coefficient");
        }
    }
}

/// Merged recursive-least-squares shards solve the penalized least squares of
/// all their rows, the prior sized at their mean weight: `(Z'WZ + δm I) β =
/// Z'Wy + δm β₀`, and the merged model has seen rows.
#[test]
fn merged_rls_shards_solve_the_least_squares_of_all_their_rows() {
    use crate::model::OnlineModel;
    let (delta, prior) = (0.7, vec![0.5, -1.0, 2.0]);
    let cfg = crate::rls::RlsCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        delta,
        coef_prior: Some(vec![prior.clone()]),
        min_weight: 0.0,
        constraints: None,
    };
    for seed in [44, 45] {
        let mut g = crate::SplitMix64::new(seed);
        let mut shards: Vec<Rls> = (0..3).map(|_| Rls::new(cfg.clone()).unwrap()).collect();
        let (mut a, mut b) = (vec![0.0; 9], vec![0.0; 3]);
        let (mut total_w, mut n) = (0.0, 0.0);
        for (s, shard) in shards.iter_mut().enumerate() {
            for _ in 0..30 {
                let x = [normal(&mut g), normal(&mut g) + s as f64];
                let w = 0.5 + 4.0 * g.uniform();
                let y = 1.0 + x[0] - x[1] + normal(&mut g);
                shard.step(&x, &[Some(y)], 1.0, w);
                let z = [1.0, x[0], x[1]];
                for i in 0..3 {
                    for j in 0..3 {
                        a[i * 3 + j] += w * z[i] * z[j];
                    }
                    b[i] += w * z[i] * y;
                }
                total_w += w;
                n += 1.0;
            }
        }
        let m = total_w / n;
        for i in 0..3 {
            a[i * 3 + i] += delta * m;
            b[i] += delta * m * prior[i];
        }
        let want = crate::oracle::solve(&a, &b);
        let refs: Vec<&Rls> = shards.iter().collect();
        let got = merge_rls(&refs).unwrap();
        near(got.n_eff(), total_w, "weight");
        for (v, w) in got.coefficients()[0].iter().zip(&want) {
            near(*v, *w, "coefficient");
        }
        let x = [0.3, -0.2];
        let step = got.predict(&x, 1.0);
        near(
            step.pred[0],
            want[0] + want[1] * x[0] + want[2] * x[1],
            "prediction",
        );
    }
}

/// Classifier shards merge only when both their configuration and their
/// options agree.
#[test]
fn classifier_shards_of_other_settings_are_refused() {
    let cfg = crate::ewclass::EwClassCfg {
        n_features: 2,
        n_classes: 2,
        covariance: crate::ewclass::Covariance::Full,
        decay: Decay::Halflife(f64::INFINITY),
        precision_prior: 1e-2,
        min_weight: 0.0,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    };
    let base = EwClass::new(cfg.clone()).unwrap();
    let same = EwClass::new(cfg.clone()).unwrap();
    assert!(merge_ewclasses(&[&base, &same]).is_ok());
    let mut other = cfg.clone();
    other.precision_prior = 2e-2;
    let cfg_differs = EwClass::new(other).unwrap();
    let opts = crate::ewclass::EwClassOpts {
        priors: Some(vec![0.2, 0.8]),
        ..Default::default()
    };
    let opts_differ = EwClass::with_opts(cfg, opts).unwrap();
    for odd in [&cfg_differs, &opts_differ] {
        let err = merge_ewclasses(&[&base, odd]).unwrap_err();
        assert!(err.contains("different settings"), "{err}");
    }
}

/// The buckets of both stores of a sketch and its zero weight.
type Contents = (Vec<(i32, f64)>, Vec<(i32, f64)>, f64);

fn contents(s: &DdSketch) -> Contents {
    (
        s.positive().buckets().collect(),
        s.negative().buckets().collect(),
        s.zero_weight(),
    )
}

/// A sketch of `n` draws of both signs and zeros, collapsed `collapses`
/// times.
fn sketch(map: &Mapping, seed: u64, n: usize, collapses: usize) -> DdSketch {
    let mut g = crate::SplitMix64::new(seed);
    let mut s = DdSketch::default();
    for i in 0..n {
        let x = (normal(&mut g) * 3.0).exp() * if i % 3 == 0 { -1.0 } else { 1.0 };
        let x = if i % 11 == 0 { 0.0 } else { x };
        s.add(
            map,
            crate::ddsketch::Slot::of(map, x),
            1.0 + g.uniform(),
            false,
        );
    }
    for _ in 0..collapses {
        s.collapse_once();
    }
    s
}

/// Merged sketches hold every bucket's summed weight, the keys below any
/// shard's collapse floor gathered into it, and a bucket limit collapses the
/// result to it, losing no weight, and leaves a sketch within it alone.
#[test]
fn merged_sketches_add_their_buckets_under_the_highest_floor() {
    let map = Mapping::new(0.05).unwrap();
    let parts = [
        sketch(&map, 46, 80, 0),
        sketch(&map, 47, 80, 45),
        sketch(&map, 48, 80, 20),
    ];
    let refs: Vec<&DdSketch> = parts.iter().collect();
    let got = merge_ddsketches(&map, &refs, None).unwrap();
    for (store, pick) in [
        (got.positive(), DdSketch::positive as fn(&DdSketch) -> &_),
        (got.negative(), DdSketch::negative),
    ] {
        let floor = parts.iter().filter_map(|s| pick(s).floor()).max();
        assert!(floor.is_some(), "a floor to gather under");
        let mut want: std::collections::BTreeMap<i32, f64> = Default::default();
        for s in &parts {
            for (k, w) in pick(s).buckets() {
                *want.entry(floor.map_or(k, |f| k.max(f))).or_default() += w;
            }
        }
        let have: Vec<(i32, f64)> = store.buckets().collect();
        assert_eq!(have.len(), want.len());
        for ((k, w), (wk, ww)) in have.into_iter().zip(want) {
            assert_eq!(k, wk);
            near(w, ww, "bucket");
        }
    }
    near(
        got.zero_weight(),
        parts.iter().map(DdSketch::zero_weight).sum(),
        "zeros",
    );

    let total = |s: &DdSketch| {
        let (p, n, z) = contents(s);
        z + p.iter().chain(&n).map(|(_, w)| w).sum::<f64>()
    };
    let len = got.buckets_len();
    for limit in [len, len + 5, len - 1, len - 4, len / 2] {
        let cut = merge_ddsketches(&map, &refs, Some(limit)).unwrap();
        assert_eq!(cut.buckets_len(), limit.min(len), "limit {limit}");
        near(total(&cut), total(&got), "weight");
        if limit >= len {
            assert_eq!(contents(&cut), contents(&got));
        }
    }
}

/// Merged per-target marginals are those of one model over all the rows, in
/// both layouts of the feature moments and for one target or two.
#[test]
fn merged_marginals_are_those_of_all_the_rows() {
    use crate::model::OnlineModel;
    let k = 3;
    for (m, layout) in [
        (1, crate::FeatureMomentLayout::PerTarget),
        (2, crate::FeatureMomentLayout::PerTarget),
        (2, crate::FeatureMomentLayout::Shared),
        (1, crate::FeatureMomentLayout::Shared),
    ] {
        let cfg = crate::MarginalCfg {
            n_features: k,
            n_targets: m,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: vec![0.0; m],
            lags: Vec::new(),
            serial_rule: None,
            cross_lags: None,
            bins: None,
            feature_moments: layout,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
        };
        let shared = matches!(layout, crate::FeatureMomentLayout::Shared);
        let mut g = crate::SplitMix64::new(49);
        let mut one = Marginal::new(cfg.clone()).unwrap();
        let mut shards: Vec<Marginal> = (0..3)
            .map(|_| Marginal::new(cfg.clone()).unwrap())
            .collect();
        for (s, shard) in shards.iter_mut().enumerate() {
            for i in 0..40 {
                let x: Vec<f64> = (0..k).map(|j| normal(&mut g) + (s + j) as f64).collect();
                let w = 0.5 + g.uniform();
                let y: Vec<Option<f64>> = (0..m)
                    .map(|t| {
                        let v = x[t] - x[2] + normal(&mut g);
                        // Under the shared layout every target is on every
                        // row; per target, rows drop out.
                        (shared || t > 0 || i % 5 != s).then_some(v)
                    })
                    .collect();
                one.step(&x, &y, 1.0, w);
                shard.step(&x, &y, 1.0, w);
            }
        }
        let refs: Vec<&Marginal> = shards.iter().collect();
        let got = merge_marginals(&refs).unwrap();
        for t in 0..m {
            for j in 0..k {
                let (a, b) = (got.pair(t, j), one.pair(t, j));
                let what = format!("m {m} shared {shared} t {t} j {j}");
                near(a.n_eff, b.n_eff, &what);
                near(a.mean_x, b.mean_x, &what);
                near(a.var_x, b.var_x, &what);
                near(a.mean_y, b.mean_y, &what);
                near(a.var_y, b.var_y, &what);
                near(a.cov, b.cov, &what);
            }
        }
    }
}

/// Merged audit moments and co-moments are the central sums of all the values,
/// whatever scale each shard kept its own at, a shard with none changing
/// nothing.
#[test]
fn merged_audit_moments_are_those_of_all_the_values() {
    let mut g = crate::SplitMix64::new(50);
    let shards: Vec<Vec<(f64, f64)>> = [(1.0, 30), (1e21, 25), (0.0, 0), (3e24, 20)]
        .iter()
        .map(|&(size, n)| {
            (0..n)
                .map(|_| {
                    let a = size * (normal(&mut g) + 0.5 + g.uniform());
                    (a, 0.3 * a + size * normal(&mut g))
                })
                .collect()
        })
        .collect();
    let moments: Vec<Moments> = shards
        .iter()
        .map(|s| {
            let mut m = Moments::default();
            s.iter().for_each(|&(a, _)| m.add(a));
            m
        })
        .collect();
    let comoments: Vec<CoMoments> = shards
        .iter()
        .map(|s| {
            let mut m = CoMoments::default();
            s.iter().for_each(|&(a, b)| m.add(a, b));
            m
        })
        .collect();
    let all: Vec<(f64, f64)> = shards.concat();
    let n = big(all.len() as f64);
    let mean_a = all.iter().fold(zero(), |s, v| s + big(v.0)) / n.clone();
    let mean_b = all.iter().fold(zero(), |s, v| s + big(v.1)) / n.clone();
    let central = |pa: u32, pb: u32| {
        all.iter().fold(zero(), |s, v| {
            let (da, db) = (big(v.0) - mean_a.clone(), big(v.1) - mean_b.clone());
            let mut t = big(1.0);
            for _ in 0..pa {
                t *= da.clone();
            }
            for _ in 0..pb {
                t *= db.clone();
            }
            s + t
        })
    };
    // Central sums over `scale^p`, the units the fields are held in.
    let over = |v: Big, scale: f64, p: u32| {
        let mut d = big(1.0);
        for _ in 0..p {
            d *= big(scale);
        }
        (v / d).to_f64().value()
    };
    let got = merge_audit_moments(&moments.iter().collect::<Vec<_>>());
    assert!(got.scale > 1.0 && moments[1].scale < got.scale);
    assert_eq!(got.n, all.len() as u64);
    near(got.mean * got.scale, mean_a.to_f64().value(), "mean");
    let m2 = over(central(2, 0), got.scale, 2);
    let rel = |x: f64, y: f64, size: f64| assert!((x - y).abs() <= 1e-12 * size, "{x} {y}");
    rel(got.m2, m2, m2);
    rel(got.m3, over(central(3, 0), got.scale, 3), m2.powf(1.5));
    rel(got.m4, over(central(4, 0), got.scale, 4), m2 * m2);

    let got = merge_audit_comoments(&comoments.iter().collect::<Vec<_>>());
    assert_eq!(got.n, all.len() as u64);
    near(got.ma, mean_a.to_f64().value(), "mean a");
    near(got.mb, mean_b.to_f64().value(), "mean b");
    let (saa, sbb) = (over(central(2, 0), 1.0, 1), over(central(0, 2), 1.0, 1));
    rel(got.saa, saa, saa);
    rel(got.sbb, sbb, sbb);
    rel(got.sab, over(central(1, 1), 1.0, 1), (saa * sbb).sqrt());
}

/// Merged isotonic fits are the fit of all the rows, their ties pooled.
#[test]
fn merged_isotonic_shards_fit_all_the_rows() {
    use crate::model::OnlineModel;
    let cfg = crate::IsotonicCfg {
        n_targets: 1,
        increasing: true,
        y_min: None,
        y_max: None,
        out_of_bounds: crate::IsotonicOutOfBounds::Clip,
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: crate::WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
    };
    let mut g = crate::SplitMix64::new(51);
    let mut one = Isotonic::new(cfg.clone()).unwrap();
    let mut shards: Vec<Isotonic> = (0..3)
        .map(|_| Isotonic::new(cfg.clone()).unwrap())
        .collect();
    for shard in &mut shards {
        for _ in 0..60 {
            let x = [(normal(&mut g) * 4.0).round() / 4.0];
            let w = 0.5 + g.uniform();
            let y = [Some(x[0] + normal(&mut g))];
            one.step(&x, &y, 1.0, w);
            shard.step(&x, &y, 1.0, w);
        }
    }
    let refs: Vec<&Isotonic> = shards.iter().collect();
    let got = merge_isotonic(&refs).unwrap();
    let ((gx, gy), (ox, oy)) = (got.fit(0), one.fit(0));
    assert!(ox.len() > 3);
    assert_eq!(gx, ox);
    for (a, b) in gy.iter().zip(&oy) {
        near(*a, *b, "level");
    }
    near(got.target_weight(0), one.target_weight(0), "weight");
}

/// A shard of small values merged with one of huge ones keeps its low parts in
/// the merged scale.
#[test]
fn merged_audit_moments_rescale_a_small_shard_to_a_huge_one() {
    let above = 1.0 + f64::EPSILON;
    let shards: [Vec<f64>; 2] = [vec![1.0, above, above], vec![1e280, 2.5e280]];
    let moments: Vec<Moments> = shards
        .iter()
        .map(|s| {
            let mut m = Moments::default();
            s.iter().for_each(|&a| m.add(a));
            m
        })
        .collect();
    assert!(moments[0].mean_lo != 0.0 && moments[0].scale == 1.0);
    let got = merge_audit_moments(&moments.iter().collect::<Vec<_>>());
    let all = shards.concat();
    let mean = all.iter().fold(zero(), |s, &v| s + big(v)) / big(all.len() as f64);
    near(got.mean * got.scale, mean.to_f64().value(), "mean");
    let low = (mean / big(got.scale) - big(got.mean)).to_f64().value();
    assert!(
        (got.mean_lo - low).abs() <= 1e-9 * got.mean.abs() * f64::EPSILON,
        "{} {low}",
        got.mean_lo
    );
}
