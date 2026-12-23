//! The weight below a sketch's median, set beside another platform's.
//!
//! One sign half of `quantile`'s residual sketch keeps `below`, the weight
//! under its median's bucket, as a running sum: a value landing under the
//! bucket adds its weight, and the bucket's moves add and take back the
//! weights they cross. The weights are over the decay since the last
//! rescale, a product of the platform's `exp2`, so each is another
//! platform's to its last bits, and what the sum's roundings leave is of
//! the size of the weights that went through it, not of `below` itself. In
//! the lowest bucket the weight below is 0 and `below` is that remainder
//! alone: `-2^-35` as macOS wrote `online_bagging_quantile`, 0 on Windows,
//! under a total of `2.7e5`, whose last bit is `2^-34`. Relative to `1 +
//! |below|`, as every other number is compared, that half of an ulp is 29
//! times the golden tolerance.
//!
//! So `below` is also taken where it is within [`ULPS`] of the half's
//! total. Every decay moved by an ulp or none at random, over 150 draws,
//! moved that fixture's by 0, 1/2 or 1. No read turns on it: the pointers,
//! and so the median, the scale and the fold's centre, are the same under
//! such a draw (`a_last_bit_of_the_decay_moves_no_read`, `stats/signed.rs`).

use rmpv::Value as V;

/// How far two platforms' `below` may part, in ulps of the half's total:
/// Windows' is 1/2 from macOS', and an ulp on each decay puts it up to 1
/// away.
const ULPS: f64 = 1.0;

fn number(map: &[(V, V)], key: &str) -> Option<f64> {
    map.iter()
        .find(|(k, _)| k.as_str() == Some(key))
        .and_then(|(_, v)| match v {
            V::F64(x) => Some(*x),
            _ => None,
        })
}

/// Whether `key` of these two maps is the weight below a sketch half's
/// median, the same within [`ULPS`] of the total `want` holds.
pub(super) fn agrees(key: &V, got: &[(V, V)], want: &[(V, V)]) -> bool {
    if key.as_str() != Some("below") {
        return false;
    }
    let (Some(g), Some(w), Some(total)) = (
        number(got, "below"),
        number(want, "below"),
        number(want, "total"),
    ) else {
        return false;
    };
    (g - w).abs() <= ULPS * (total.next_up() - total)
}

/// Two halves as the state holds them, the numbers macOS and Windows wrote
/// for `online_bagging_quantile`, and the ones about the bound.
#[test]
fn a_weight_below_is_held_in_ulps_of_its_total() {
    let half = |below: f64, total: f64| {
        V::Map(vec![
            ("buckets".into(), V::Array(vec![V::F64(total)])),
            ("lo".into(), V::from(-176)),
            ("total".into(), V::F64(total)),
            ("at".into(), V::from(-176)),
            ("below".into(), V::F64(below)),
        ])
    };
    let total: f64 = 267_206.551_808_411_43;
    let bit = f64::powi(2.0, -35);
    assert_eq!(total.next_up() - total, 2.0 * bit);
    let differs = |below: f64, bound: f64| {
        super::first_difference(&half(below, total), &half(-bit, total), bound, "pos")
    };
    assert_eq!(differs(0.0, super::TOL), None, "Windows' against macOS'");
    assert_eq!(differs(-3.0 * bit, super::TOL), None, "an ulp below");
    assert_eq!(differs(bit, super::TOL), None, "an ulp above");
    for below in [2.0 * bit, -4.0 * bit, 1.0, f64::NAN, f64::INFINITY] {
        let why = differs(below, super::TOL).unwrap_or_else(|| panic!("{below:e} was taken"));
        assert!(why.starts_with("pos.\"below\""), "{why}");
    }
    // A case held to the bit is, here as everywhere.
    assert!(differs(0.0, 0.0).is_some());
    // The total is no more loosely held for it.
    let far = super::first_difference(
        &half(0.0, total * (1.0 + 1e-9)),
        &half(0.0, total),
        super::TOL,
        "pos",
    );
    assert!(far.is_some());
}
