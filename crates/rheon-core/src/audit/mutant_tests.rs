//! The audit's edges: what its refusal names at the lowest precision, the
//! unit-root statistic's two forms and its fewest rows, the many-shard merge's
//! counters and digest, and a windowed sketch's count past linear counting.

use super::hll::{Hll, MIN_DISTINCT_PRECISION, SlidingHll, reg_and_rank, splitmix64};
use super::*;

fn cfg(distinct_cap: usize) -> AuditCfg {
    AuditCfg {
        n_columns: 1,
        pairs: false,
        distinct_cap,
        gap_cap: None,
        has_clock: false,
        distinct: None,
    }
}

fn fed(c: &AuditCfg, xs: &[f64]) -> Audit {
    let mut m = Audit::new(c.clone()).unwrap();
    for &v in xs {
        m.step(&[v], &[], 1.0, 1.0);
    }
    m
}

/// A state past its cap names a lower precision while there is one, and at
/// the lowest does not.
#[test]
fn a_state_past_its_cap_names_a_lower_precision_only_where_there_is_one() {
    let refusal = |p: u8| {
        let c = AuditCfg {
            distinct: Some(Box::new(AuditDistinctCfg {
                precision: Some(p),
                window_rows: None,
                window_clock: None,
                closed: WindowClosed::Right,
                max_state_bytes: Some(2_000),
            })),
            ..cfg(64)
        };
        c.validate().unwrap_err()
    };
    let lowest = refusal(MIN_DISTINCT_PRECISION);
    assert!(lowest.contains("past"), "{lowest}");
    assert!(!lowest.contains("distinct_precision"), "{lowest}");
    let above = refusal(MIN_DISTINCT_PRECISION + 1);
    assert!(above.contains("Lower distinct_precision"), "{above}");
}

/// The unit-root statistic reads nothing from fewer than 3 pairs: two pairs
/// lie on their own line, and the rounding of that fit's residuals (above 0
/// for these values) is no spread to read it from.
#[test]
fn the_unit_root_t_needs_three_pairs() {
    let c = cfg(8);
    let three = [0.035950898000757014, 0.4740407514118974, 0.8037508229745818];
    let t = fed(&c, &three).column(0).unit_root_t;
    assert!(t.is_nan(), "{t}");
}

/// `τ` is the same at every scale of the pairs: where `(n − 2) S_aa` passes
/// the doubles it is read from the square roots, to the same value.
#[test]
fn the_unit_root_t_of_a_huge_spread_is_the_scaled_ones() {
    let at = |s: f64| {
        CoMoments {
            n: 10,
            saa: 1.0 * s,
            sbb: 1.0 * s,
            sab: 0.5 * s,
            ..CoMoments::default()
        }
        .unit_root_t()
    };
    // ρ = 1/2, the sum of squared residuals 3/4, so τ = −1/2 / √(3/32).
    let want = -0.5 / (0.75f64 / 8.0).sqrt();
    for s in [1.0, 5e307] {
        assert!((at(s) - want).abs() < 1e-14 * want.abs(), "{s}: {}", at(s));
    }
}

/// Agarwal et al.'s merge of many Misra-Gries summaries: the counters are
/// added, past the cap the `(cap + 1)`-th largest is taken from each, and the
/// decrements are every shard's and that one.
#[test]
fn many_shards_counters_merge_as_misra_gries_summaries_do() {
    let c = cfg(2);
    let a = fed(&c, &[1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
    let b = fed(&c, &[1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]);
    let m = Audit::merge_many_exact(&[&a, &b]).unwrap();
    let counts = &m.columns[0].counts;
    // Past its cap of 2, `b` has decremented twice, to 2 and 3 at 1 each. The
    // sums are then 5, 4 and 1: the third largest, 1, is taken from each, and
    // the decrements are 0, 2 and that 1.
    assert_eq!(
        counts
            .counts
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect::<Vec<_>>(),
        vec![(1.0f64.to_bits(), 4), (2.0f64.to_bits(), 3)]
    );
    assert_eq!((counts.decrements, counts.over), (3, true));
    // A shard that had already decremented brings its decrements with it.
    let again = Audit::merge_many_exact(&[&m, &fed(&c, &[1.0])]).unwrap();
    assert_eq!(again.columns[0].counts.decrements, 3);
    assert!(again.columns[0].counts.over);
}

/// The merged digest keeps the uniform rank resolution: with `n` values each
/// centroid holds at most `2n / COMPRESSION` of them, and two neighbours
/// together more than that.
#[test]
fn many_shards_digest_keeps_its_rank_resolution() {
    let shard = |seed: u64| {
        let mut s = seed;
        let xs: Vec<f64> = (0..6_000)
            .map(|_| {
                s = splitmix64(s);
                (s >> 11) as f64
            })
            .collect();
        fed(&cfg(16), &xs)
    };
    let (a, b) = (shard(1), shard(2));
    let m = Audit::merge_many_exact(&[&a, &b]).unwrap();
    let d = &m.columns[0].digest;
    assert!(d.buffer.is_empty());
    let n: f64 = d.centroids.iter().map(|c| c.1).sum();
    assert_eq!(n, 12_000.0);
    let cap = 2.0 * n / COMPRESSION;
    for c in &d.centroids {
        assert!(c.1 <= cap, "a centroid of {} past {cap}", c.1);
    }
    for w in d.centroids.windows(2) {
        assert!(
            w[0].1 + w[1].1 > cap,
            "{} and {} within {cap}",
            w[0].1,
            w[1].1
        );
    }
}

/// Past linear counting a windowed sketch's count without its expired rows is
/// the plain sketch's count of the rows left.
#[test]
fn a_windowed_count_past_linear_counting_is_the_left_rows_count() {
    let p = 8u8;
    let mut sliding: SlidingHll<u64> = SlidingHll::new(p);
    let mut left = Hll::new(p);
    for t in 0..6_000u64 {
        let k = splitmix64(t + 1);
        sliding.add_key(k, t);
        if t >= 3_000 {
            left.add_key(k, p);
        }
    }
    let got = sliding.count_excluding(|s| s < 3_000);
    assert_eq!(got.to_bits(), left.count(p).to_bits());
    assert!(got > 5.0 * 256.0, "past linear counting: {got}");
}

/// A register a merge refills with a later, higher rank still expires: the
/// later entry is found when its own stamp leaves the window.
#[test]
fn a_merged_register_expires_at_its_new_heads_stamp() {
    let p = 8u8;
    let (j, low) = reg_and_rank(splitmix64(1), p);
    let k1 = splitmix64(1);
    let k2 = (2..100_000u64)
        .map(splitmix64)
        .find(|&k| {
            let (i, r) = reg_and_rank(k, p);
            i == j && r > low
        })
        .unwrap();
    let mut a: SlidingHll<u64> = SlidingHll::new(p);
    a.add_key(k1, 1);
    let mut b: SlidingHll<u64> = SlidingHll::new(p);
    b.add_key(k2, 5);
    a.merge(&b, |_| true);
    a.trim(|s| s <= 3);
    assert!(a.count_current() > 0.0, "the later entry is held");
    a.trim(|s| s <= 5);
    assert_eq!(a.count_current(), 0.0);
}
