//! The plain arithmetic at the ends of the doubles, the mapping's readings,
//! the slot of a value and the Bernoulli divergence, against their
//! definitions.

use super::*;

/// A subnormal whose mantissa is past `sqrt 2` is split like any other: it is
/// halved and its exponent goes up, on top of the 54 bits it was scaled by.
#[test]
fn a_subnormal_past_sqrt_two_has_the_log_of_its_parts() {
    // 1.5 * 2^-1060, which is 3 * 2^13 of the smallest subnormal.
    let x = f64::from_bits(3 << 13);
    let want = -1060.0 + 1.5f64.log2();
    assert!((log2(x) - want).abs() <= 1e-12, "{} {want}", log2(x));
}

/// Outside the exponents a double's own field holds, `2^y` is scaled in two
/// steps: exact where `y` is whole, infinite above the doubles and 0 below
/// them.
#[test]
fn powers_of_two_past_the_normal_range_are_exact_or_saturate() {
    for (y, bits) in [
        (-1022.0, 1u64 << 52),
        (-1023.0, 1 << 51),
        (-1030.0, 1 << 44),
        (-1074.0, 1),
    ] {
        assert_eq!(exp2(y).to_bits(), bits, "{y}");
    }
    // Between whole exponents, down in the subnormals and at the top.
    for y in [-1030.5, -1050.25, 1022.5, 1023.5] {
        let (got, want) = (exp2(y), y.exp2());
        assert!(
            (got - want).abs() <= want * 1e-9 && got.is_finite() && got > 0.0,
            "{y}: {got:e} {want:e}"
        );
    }
    for y in [1024.0, 1025.5, 1500.0, 2200.0, 1e300] {
        assert_eq!(exp2(y), f64::INFINITY, "{y}");
    }
    for y in [-1076.0, -2000.0, -2200.0, -1e300] {
        assert_eq!(exp2(y).to_bits(), 0, "{y}");
    }
}

/// The mapping reports the accuracy it was made with and the multiplier
/// `ln 2 / ln gamma`, and its keys are `ceil(log2(x) mu)` with that `mu`.
#[test]
fn a_mapping_reads_out_its_accuracy_and_multiplier() {
    for a in [0.01, crate::EW_QUANTILE_ALPHA, 0.3] {
        let m = Mapping::new(a).unwrap();
        assert_eq!(m.relative_accuracy(), a);
        let want = std::f64::consts::LN_2 / (2.0 * a / (1.0 - a)).ln_1p();
        assert!(
            (m.multiplier() - want).abs() <= 1e-13 * want,
            "{a}: {} {want}",
            m.multiplier()
        );
        for x in [1e-3, 0.7, 5.0, 3e8] {
            assert_eq!(m.key(x), (x.log2() * m.multiplier()).ceil() as i32);
        }
    }
}

/// A magnitude at `-min_possible` counts as 0, and the next below it goes to
/// the negative store by its magnitude, however large.
#[test]
fn a_negative_value_goes_by_its_magnitude_past_the_zero_band() {
    let m = Mapping::new(0.01).unwrap();
    assert_eq!(Slot::of(&m, -m.min_possible()), Slot::Zero);
    for x in [1e-3, 7.0, 1e300] {
        assert_eq!(Slot::of(&m, -x), Slot::Neg(m.key(x)), "{x:e}");
    }
}

/// `D(q || p) = q ln(q/p) + (1-q) ln((1-q)/(1-p))`, with `0 ln 0 = 0` at the
/// ends.
#[test]
fn the_bernoulli_divergence_is_its_two_terms() {
    let term = |x: f64, y: f64| if x == 0.0 { 0.0 } else { x * (x / y).ln() };
    for p in [0.2, 0.6] {
        for q in [0.0, 0.1, 0.3, 0.7, 0.95, 1.0] {
            let want = term(q, p) + term(1.0 - q, 1.0 - p);
            let got = kl_bernoulli(q, p);
            assert!((got - want).abs() <= 1e-14, "{q} {p}: {got} {want}");
        }
        assert_eq!(kl_bernoulli(p, p), 0.0);
    }
}
