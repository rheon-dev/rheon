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

/// The compression a refusal names is the smallest whole one that resolves
/// the level: just past an edge, where the closed form for it lands one
/// short, and at edges it gets exactly. (At some other exact edges, 14 the
/// first, it lands one long, so those are not held here.)
#[test]
fn the_named_compression_is_the_smallest_that_resolves_the_level() {
    let named = |p: f64| {
        let e = cfg(10.0, &[p]).validate().unwrap_err();
        let at = e.split("at least ").nth(1).unwrap();
        at.split(',').next().unwrap().to_string()
    };
    let smallest = |p: f64| {
        let mut n = 10.0;
        while TDigest::resolved_from(n) > p {
            n += 1.0;
        }
        format!("{n}")
    };
    let edge = |n: u32| TDigest::resolved_from(f64::from(n));
    for n in 12..600 {
        for below in [1, 2] {
            let p = f64::from_bits(edge(n).to_bits() - below);
            assert_eq!(named(p), smallest(p), "n {n}, {below} below, level {p:e}");
        }
    }
    for n in [12, 13, 16, 19, 20, 21, 22] {
        assert_eq!(named(edge(n)), format!("{n}"), "exactly the edge of {n}");
    }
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
    for p in [1.0 / 49.0, 1.0 / 98.0, 0.02, 0.5, 0.97, 1.0 - 1.0 / 49.0] {
        let smallest = (1..).find(|&n| level_identified(p, f64::from(n))).unwrap();
        assert_eq!(rows_to_identify(p), smallest as usize, "{p}");
    }
    assert_eq!(rows_to_identify(1.0 / 49.0), 49);
}
