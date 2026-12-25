//! CCIPCA where `|v|²` is at or below the least normal double, and the load
//! of an older state whose directions came off the unit there.

use super::*;
use crate::{Decay, OnlineModel};

fn ccipca() -> StreamPca {
    StreamPca::new(StreamPcaCfg {
        n_features: 3,
        n_components: 2,
        method: PcaMethod::Ccipca,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        learning_rate: None,
        max_state_bytes: None,
    })
    .unwrap()
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Rows of a few directions, scaled by `by`.
fn learned(by: f64) -> StreamPca {
    let mut m = ccipca();
    let mut s = 9u64;
    for _ in 0..60 {
        let (a, b) = (lcg(&mut s), lcg(&mut s));
        let x = [by * (3.0 * a + b), by * (a - b), by * (0.5 * b)];
        m.step(&x, &[], 1.0, 1.0);
    }
    m
}

/// A stream's directions do not depend on its unit: the same rows times
/// `2^-266`, whose variances leave `|v|²` below the normal doubles, give the
/// same unit directions, and variances times `2^-532`.
#[test]
fn the_directions_do_not_depend_on_the_unit() {
    let by = 2f64.powi(-266);
    let (big, small) = (learned(1.0), learned(by));
    for (a, b) in big.rows.iter().zip(&small.rows) {
        assert!((a - b).abs() < 1e-6, "{:?} {:?}", big.rows, small.rows);
    }
    for (a, b) in big.vals.iter().zip(&small.vals) {
        assert!(*a > 0.0);
        let want = a * by * by;
        assert!((b - want).abs() <= 1e-6 * want, "{b:e} {want:e}");
    }
}

/// At `|v|²` of exactly the least normal double the direction and its
/// variance are read as above it: a row with no news leaves a variance of
/// `2^-511` what it was.
#[test]
fn a_variance_at_the_least_normal_square_is_kept() {
    let mut m = learned(1.0);
    let v = 2f64.powi(-511);
    assert_eq!(v * v, f64::MIN_POSITIVE);
    m.rows = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    m.vals = vec![v, 1.0];
    m.scratch.d = vec![0.0; 3];
    m.learn_ccipca(1.0, 0.0);
    assert_eq!(m.vals, vec![v, 1.0]);
    assert_eq!(m.rows, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
}

/// Loading a state of 2.2.0: a direction within the tolerance of a unit row,
/// or a row of zeros, is left as it is to the bit; a row off the unit at a
/// variance not below `√` of the least normal double is not repaired, and the
/// state is refused.
#[test]
fn an_older_state_is_repaired_only_where_the_variance_is_tiny() {
    let least = f64::MIN_POSITIVE.sqrt();
    let of_2_2_0 = |m: &StreamPca| State {
        schema_version: 75,
        ..m.state()
    };
    let mut m = learned(1.0);
    // Every direction the state keeps: the first two set here, the rest none.
    let q = m.vals.len();
    let set = |m: &mut StreamPca, rows: [f64; 6], vals: [f64; 2]| {
        m.rows = vec![0.0; 3 * q];
        m.rows[..6].copy_from_slice(&rows);
        m.vals = vec![0.0; q];
        m.vals[..2].copy_from_slice(&vals);
    };
    set(
        &mut m,
        [1.0 + 1e-12, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.9 * least, 0.0],
    );
    let back = StreamPca::restore(&of_2_2_0(&m)).expect("unit and zero rows");
    assert_eq!(back.rows, m.rows);
    let off = [0.9, 0.0, 0.0, 0.0, 1.0, 0.0];
    set(&mut m, off, [least, 0.5 * least]);
    assert!(StreamPca::restore(&of_2_2_0(&m)).is_err());
    set(&mut m, off, [0.9 * least, 0.5 * least]);
    let back = StreamPca::restore(&of_2_2_0(&m)).expect("repaired");
    assert_eq!(back.rows[..6], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
}
