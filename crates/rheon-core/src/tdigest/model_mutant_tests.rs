//! `TDigestModel`'s tests for what a changed operator could slip past, read
//! against the module's rules.

use super::*;

fn cfg(compression: f64, levels: &[f64]) -> TDigestModelCfg {
    TDigestModelCfg {
        n_targets: 1,
        compression,
        levels: levels.to_vec(),
        max_state_bytes: None,
        decay: no_decay(),
    }
}

/// A level exactly at the compression's resolved edge is taken, one just
/// nearer the end of the range is refused, naming a compression that resolves
/// it.
#[test]
fn the_resolved_edge_itself_is_taken() {
    let edge = TDigest::resolved_from(100.0);
    assert_eq!(cfg(100.0, &[edge]).validate(), Ok(()));
    let nearer = edge * (1.0 - 1e-9);
    let e = cfg(100.0, &[nearer]).validate().unwrap_err();
    assert!(e.contains("falls in its outer half"), "{e}");
    assert!(e.contains("at least 101"), "{e}");
}

/// PLAN 1011: the compression a refusal names is ALWAYS the exact smallest
/// whole one that resolves the level (`need` accepted, `need - 1` refused),
/// across every exact edge (including `n = 14`, `p = 2.4757783024395186e-2`),
/// just below each edge, large `n` near 1e6 where `1 - cos` quantizes into
/// plateaus, and extreme tiny `p = 1e-300`.
#[test]
fn the_named_compression_is_the_smallest_that_resolves_the_level() {
    let named_from = |comp: f64, p: f64| -> u64 {
        let e = cfg(comp, &[p]).validate().unwrap_err();
        let at = e.split("at least ").nth(1).unwrap();
        at.split(',').next().unwrap().parse().unwrap()
    };
    let assert_exact = |comp: f64, p: f64| -> u64 {
        let need = named_from(comp, p);
        let at = |c: f64| TDigestModelCfg {
            max_state_bytes: Some(u64::MAX),
            ..cfg(c, &[p])
        };
        assert!(
            at(need as f64).validate().is_ok(),
            "comp={comp} p={p:e}: named {need} must be accepted"
        );
        assert!(
            at((need - 1) as f64).validate().is_err(),
            "comp={comp} p={p:e}: {need}-1 must be refused"
        );
        need
    };
    // Exact PLAN 1011 reproduction: compression 10, p = 2.4757783024395186e-2 -> 14.
    assert_eq!(assert_exact(10.0, 2.4757783024395186e-2), 14);
    assert_eq!(assert_exact(10.5, 2.4757783024395186e-2), 14);
    let edge = |n: u32| TDigest::resolved_from(f64::from(n));
    for n in 11..600 {
        let p_edge = edge(n);
        assert_eq!(assert_exact(10.0, p_edge), u64::from(n), "exact edge {n}");
        // `1.0 - (1.0 - p_edge)` may round 1 ULP below `p_edge`, so the exact
        // minimum for `1.0 - p_edge` is either `n` or `n + 1`, and `assert_exact`
        // holds that `need` is accepted and `need - 1` is refused.
        let upper_need = assert_exact(10.0, 1.0 - p_edge);
        assert!(
            upper_need == u64::from(n) || upper_need == u64::from(n) + 1,
            "upper exact edge {n}: {upper_need}"
        );
        for below in [1, 2] {
            let p = f64::from_bits(p_edge.to_bits() - below);
            assert_eq!(
                assert_exact(10.0, p),
                u64::from(n) + 1,
                "n {n}, {below} below, level {p:e}"
            );
        }
    }
    // Large compressions where `(1 - cos) / 4` quantizes onto plateaus:
    // the reported minimum is always exact (`need` accepted, `need - 1` refused).
    for n in [10_000u32, 100_000, 999_951, 999_952, 999_966, 1_000_000] {
        let p = edge(n);
        let need = assert_exact(10.0, p);
        assert!(need <= u64::from(n), "n={n} need={need}");
    }
    // Extreme tail level resolves cleanly without hanging or overflowing.
    let extreme = assert_exact(10.0, 1e-300);
    assert!(extreme > 100_000_000 && extreme < u64::from(u32::MAX));
}

/// `split` writes a positive number as `m 2^e` with `m` in [1, 2), normal or
/// subnormal.
#[test]
fn split_takes_a_number_apart_into_mantissa_and_exponent() {
    for (x, want) in [
        (1.0, (1.0, 0)),
        (6.0, (1.5, 2)),
        (0.375, (1.5, -2)),
        (f64::MIN_POSITIVE, (1.0, -1022)),
        (f64::MIN_POSITIVE / 4.0, (1.0, -1024)),
        (f64::from_bits(3), (1.5, -1073)),
    ] {
        assert_eq!(split(x), want, "{x:e}");
    }
}

/// The fewest rows that identify a level is the smallest count the rule
/// takes, also where `ceil(1 / p)` falls one short: `49 * (1 / 49)` rounds
/// below 1, so 48 rows do not identify `1 / 49`.
#[test]
fn rows_to_identify_is_the_smallest_count_that_identifies() {
    // The double below 0.2: `5 p` rounds below 1, so 4 rows do not do.
    let p = f64::from_bits(0.2f64.to_bits() - 1);
    assert_eq!(rows_to_identify(p), 5);
    for p in [1.0 / 49.0, 1.0 / 98.0, 0.02, 0.5, 0.97, 1.0 - 1.0 / 49.0] {
        let smallest = (1..).find(|&n| level_identified(p, f64::from(n))).unwrap();
        assert_eq!(rows_to_identify(p), smallest as usize, "{p}");
    }
}

/// A forward scale that reaches the ceiling exactly is brought down, so the
/// state saved on any row loads again.
#[test]
fn a_state_saved_at_the_ceiling_loads() {
    let mut m = TDigestModel::new(TDigestModelCfg {
        decay: Decay::Lam(0.5),
        ..cfg(20.0, &[0.5])
    })
    .unwrap();
    for i in 0..200 {
        m.step(&[], &[Some(f64::from(i % 7))], 1.0, 1.0);
        assert!(TDigestModel::restore(&m.state()).is_ok(), "row {i}");
    }
}

/// Before a row a target holds no effective rows: 0, not the `0 / 0` of the
/// formula.
#[test]
fn effective_rows_before_any_row_are_zero() {
    let m = TDigestModel::new(cfg(20.0, &[0.5])).unwrap();
    assert_eq!(m.effective_rows(0), 0.0);
}

/// The bytes are the model's fields, each target's digest and two sums, and
/// each level.
#[test]
fn the_bytes_are_the_fields_the_digests_the_sums_and_the_levels() {
    let mut c = cfg(20.0, &[0.25, 0.5, 0.75]);
    c.n_targets = 2;
    let m = TDigestModel::new(c).unwrap();
    let want =
        std::mem::size_of::<TDigestModel>() + 2 * std::mem::size_of::<TDigest>() + 2 * 16 + 3 * 8;
    assert_eq!(m.bytes(), want as u64);
}

/// A level withheld because the rows do not identify it is named as beyond
/// the sample; once they do, nothing is withheld.
#[test]
fn a_withheld_level_is_named_as_beyond_the_sample() {
    let mut m = TDigestModel::new(cfg(20.0, &[0.25])).unwrap();
    for i in 0..3 {
        let step = m.step(&[], &[Some(f64::from(i))], 1.0, 1.0);
        assert_eq!(step.withheld, crate::Reason::LevelBeyondSample, "row {i}");
    }
    let step = m.step(&[], &[Some(3.0)], 1.0, 1.0);
    assert_eq!(step.withheld, crate::Reason::None);
}

/// The model reports its shape: a target column each, no features, and per
/// target and level a quantile and a tail mean.
#[test]
fn the_model_reports_its_shape() {
    let mut c = cfg(20.0, &[0.1, 0.25, 0.5, 0.9]);
    c.n_targets = 3;
    let m = TDigestModel::new(c).unwrap();
    assert_eq!(OnlineModel::n_targets(&m), 3);
    assert_eq!(OnlineModel::n_features(&m), 0);
    assert_eq!(OnlineModel::n_outputs(&m), 3 * 2 * 4);
}
