//! `StreamPca`'s tests for what a changed operator could slip past: the
//! refusals at their exact edges, the state's size and the settings' words,
//! read against the module docs and the state's own encoding.

use super::*;
use crate::{Decay, OnlineModel};

fn cfg(k: usize, r: usize, method: PcaMethod) -> StreamPcaCfg {
    StreamPcaCfg {
        n_features: k,
        n_components: r,
        method,
        decay: Decay::Lam(0.9),
        min_weight: 0.0,
        learning_rate: None,
        max_state_bytes: None,
    }
}

/// A method's name is the word a spec writes for it, which is the word it is
/// saved as, and the refusal of a rate under another method says it.
#[test]
fn a_method_is_named_as_a_spec_writes_it() {
    for (method, word) in [
        (PcaMethod::Svd, "svd"),
        (PcaMethod::Ccipca, "ccipca"),
        (PcaMethod::Oja, "oja"),
    ] {
        assert_eq!(method.name(), word);
        let saved = rmp_serde::to_vec(&method).unwrap();
        assert_eq!(rmp_serde::from_slice::<String>(&saved).unwrap(), word);
    }
    for method in [PcaMethod::Svd, PcaMethod::Ccipca] {
        let e = StreamPca::new(StreamPcaCfg {
            learning_rate: Some(1.0),
            ..cfg(3, 2, method)
        })
        .unwrap_err();
        assert!(
            e.contains(&format!("the method is \"{}\"", method.name())),
            "{e}"
        );
    }
}

/// With no features at all, the refusal is that there are none: it does not
/// also call one component more than the zero features.
#[test]
fn no_features_is_refused_for_the_features_alone() {
    let e = StreamPca::new(cfg(0, 1, PcaMethod::Svd)).unwrap_err();
    assert!(e.contains("at least one feature"), "{e}");
    assert!(!e.contains("at most the number of features"), "{e}");
}

/// A state of exactly `max_state_bytes` fits under it, and one byte less
/// refuses it.
#[test]
fn a_state_of_exactly_the_cap_fits() {
    let base = cfg(7, 3, PcaMethod::Svd);
    let bytes = base.state_bytes();
    let with = |cap: u64| {
        StreamPca::new(StreamPcaCfg {
            max_state_bytes: Some(cap),
            ..base.clone()
        })
    };
    assert!(with(bytes).is_ok());
    assert!(
        with(bytes - 1)
            .unwrap_err()
            .contains("past max_state_bytes")
    );
}

/// Before a row of weight there is no effective count of rows: Kish's `N` is
/// 0, not the `0 / 0` of its formula.
#[test]
fn kishs_count_before_any_weight_is_zero() {
    let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Svd)).unwrap();
    assert_eq!(m.n_kish(), 0.0);
    m.step(&[1.0, 2.0, 3.0], &[], 1.0, 0.0);
    assert_eq!(m.n_kish(), 0.0);
}

/// Nothing is emitted below `min_weight`, and everything from the row where
/// the weight reaches it: the row whose weight before it is exactly
/// `min_weight` is emitted, the one before is not.
#[test]
fn the_row_at_min_weight_is_emitted() {
    let base = StreamPcaCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ..cfg(3, 1, PcaMethod::Svd)
    };
    let mut plain = StreamPca::new(base.clone()).unwrap();
    let mut gated = StreamPca::new(StreamPcaCfg {
        min_weight: 30.0,
        ..base
    })
    .unwrap();
    for i in 0..40 {
        let t = f64::from(i);
        let x = [
            10.0 * (1.7 * t).sin(),
            (2.9 * t).cos(),
            0.1 * (0.37 * t).sin(),
        ];
        let p = plain.step(&x, &[], 1.0, 1.0);
        let g = gated.step(&x, &[], 1.0, 1.0);
        assert_eq!(g.n_eff, t);
        if i >= 6 {
            assert!(p.pred[0].is_finite(), "row {i}");
        }
        assert_eq!(g.pred[0].is_finite(), t >= 30.0, "row {i}");
    }
}

/// An `oja` model of `k` columns and two components (three directions kept
/// where `k` allows), with the directions, variances and the row's deviation
/// set by hand.
fn oja_with(k: usize, rows: &[f64], vals: &[f64], d: &[f64]) -> StreamPca {
    let mut m = StreamPca::new(cfg(k, 2, PcaMethod::Oja)).unwrap();
    m.rows = rows.to_vec();
    m.vals = vals.to_vec();
    m.scratch.d = d.to_vec();
    m.scratch.p = vec![0.0; vals.len()];
    m
}

/// Where the rate `b / tr` is past the doubles (no trace at all, or a trace
/// that has decayed to a subnormal) there is nothing to learn a direction
/// from: the directions stay as they are and each variance ages by `a`.
#[test]
fn oja_with_no_finite_rate_only_ages_the_variances() {
    let rows = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    for tr_new in [0.0, 1e-320] {
        let mut m = oja_with(3, &rows, &[2.0, 1.0, 0.0], &[3.0, 5.0, 7.0]);
        m.learn_oja(0.5, 0.25, 0.5, tr_new);
        assert_eq!(m.rows, rows, "trace {tr_new:e}");
        assert_eq!(m.vals, [1.0, 0.5, 0.0], "trace {tr_new:e}");
    }
}

/// A direction that the ones before it leave nothing of has no direction and
/// no variance, and a row with no deviation starts none: zeros, never the
/// `0 / 0` of normalizing nothing.
#[test]
fn oja_leaves_nothing_of_a_direction_as_zero_not_not_a_number() {
    let rows = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut m = oja_with(3, &rows, &[2.0, 1.0, 0.0], &[0.0, 0.0, 0.0]);
    m.learn_oja(0.5, 0.25, 0.5, 1.0);
    assert_eq!(m.rows, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(m.vals, [1.0, 0.0, 0.0]);
}

/// The direction a row starts is what is left of the row once the started
/// directions are taken out of it: orthonormal to them, with the variance
/// `a b |residual|^2`.
#[test]
fn oja_starts_a_direction_from_the_residual_of_the_row() {
    let k = 4;
    // Two orthonormal directions, neither along an axis.
    let e0 = [0.5, 0.5, 0.5, 0.5];
    let e1 = [0.5, -0.5, 0.5, -0.5];
    let d = [3.0, -1.0, 0.5, 2.0];
    let mut rows = Vec::new();
    rows.extend(e0);
    rows.extend(e1);
    rows.extend([0.0; 4]);
    let mut m = oja_with(k, &rows, &[4.0, 2.0, 0.0], &d);
    let (a, ab, b) = (0.8, 0.16, 0.2);
    m.learn_oja(a, ab, b, 5.0);
    let row = |i: usize| m.rows[i * k..(i + 1) * k].to_vec();
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>();
    for i in 0..3 {
        for j in 0..3 {
            let want = if i == j { 1.0 } else { 0.0 };
            let g = dot(&row(i), &row(j));
            assert!((g - want).abs() < 1e-14, "G[{i}][{j}] = {g}");
        }
    }
    let residual: Vec<f64> = (0..k)
        .map(|t| d[t] - dot(&d, &row(0)) * row(0)[t] - dot(&d, &row(1)) * row(1)[t])
        .collect();
    let u2 = dot(&residual, &residual);
    assert!(u2 > 1.0, "the row is not in the plane: {u2}");
    assert!((m.vals[2] - ab * u2).abs() <= 1e-13 * ab * u2);
    for (got, r) in row(2).iter().zip(&residual) {
        assert!((got - r / u2.sqrt()).abs() < 1e-13);
    }
}

/// A new direction is started as soon as the rows give one that is not in the
/// plane of those before it, one direction a row, up to the kept count.
#[test]
fn oja_starts_every_kept_direction() {
    let mut m = StreamPca::new(cfg(4, 2, PcaMethod::Oja)).unwrap();
    for i in 0..10 {
        let t = f64::from(i);
        let x = [
            5.0 * (1.3 * t).sin(),
            3.0 * (2.1 * t).cos(),
            2.0 * (0.7 * t).sin(),
            (0.4 * t * t).cos(),
        ];
        m.step(&x, &[], 1.0, 1.0);
    }
    for j in 0..3 {
        let n: f64 = m.rows[j * 4..(j + 1) * 4].iter().map(|v| v * v).sum();
        assert!((n - 1.0).abs() < 1e-12, "direction {j}: |e|^2 = {n}");
        assert!(m.vals[j] > 0.0, "direction {j}");
    }
}

/// Under a decay that forgets all but the last row, Kish's `N` is exactly 1
/// while the direction still has a variance: one effective row tells no
/// component apart.
#[test]
fn one_effective_row_tells_no_component_apart() {
    let mut m = StreamPca::new(StreamPcaCfg {
        decay: Decay::Lam(1e-20),
        ..cfg(1, 1, PcaMethod::Svd)
    })
    .unwrap();
    for x in [1.0, 5.0, -3.0, 2.0] {
        m.step(&[x], &[], 1.0, 1.0);
    }
    assert_eq!(m.n_kish(), 1.0);
    assert!(m.directions().1[0] > 0.0);
    assert!(!m.separated(0));
    assert!(
        m.step(&[1.0], &[], 1.0, 1.0)
            .pred
            .iter()
            .all(|v| v.is_nan())
    );
}

/// The neighbour above with no variance (the deflation order of `ccipca` and
/// `oja` is not by variance) is told apart once the rows could have given it
/// some: for the neighbour at index `i`, once `N > i + 1`.
#[test]
fn a_neighbour_above_with_no_variance_is_told_apart_by_its_index() {
    let apart = |vals: &[f64], j: usize, n: f64| {
        let fourth: Vec<f64> = vals.iter().map(|l| l * l).collect();
        Gaps {
            vals,
            fourth: &fourth,
            scale: 0,
            n,
            floor: 1e-14,
        }
        .separated(j)
    };
    // Index 0 above component 1: `N > 1`.
    assert!(apart(&[0.0, 4.0], 1, 1.5));
    // Index 1 above component 2: `N > 2`.
    assert!(!apart(&[4.0, 0.0, 2.0], 2, 2.0));
    assert!(apart(&[4.0, 0.0, 2.0], 2, 2.5));
}

/// A direction seen for the first time makes its largest entry positive, the
/// first of equal ones; one that is not started keeps its zeros as they are
/// (the sign rule does not turn them into negative zeros).
#[test]
fn the_sign_rule_takes_the_first_of_a_tie_and_leaves_zeros_alone() {
    let mut rows = [-0.6, 0.6, 0.0, 0.0];
    sign_for_continuity(&mut rows[..2], &[0.0, 0.0], 2);
    assert_eq!(&rows[..2], &[0.6, -0.6]);
    sign_for_continuity(&mut rows[2..], &[0.0, 0.0], 2);
    assert!(rows[2..].iter().all(|v| v.to_bits() == 0.0f64.to_bits()));
}

/// A residual above the rounding of the deflation is a new direction,
/// however small beside the row; one at that rounding is not.
#[test]
fn a_small_residual_above_the_rounding_starts_a_direction() {
    let rows = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    // A gain that barely turns the started direction toward the row.
    let start = |residual: f64| {
        let mut m = oja_with(3, &rows, &[1.0, 0.0, 0.0], &[1.0, residual, 0.0]);
        m.learn_oja(0.8, 0.16, 0.2, 1e6);
        m
    };
    let m = start(1e-10);
    assert!((m.rows[4] - 1.0).abs() < 1e-12, "{:?}", &m.rows[3..6]);
    assert!(m.vals[1] > 0.0);
    assert!(start(1e-17).rows[3..6].iter().all(|v| *v == 0.0));
}

/// Rows `(1, 0, 0)` and `(1, h, 0)` have singular values whose squares are
/// `2` and `h^2 / 2` to first order. The small one is the row's own, far
/// above the rounding of the rotation that leaves it, and is kept.
#[test]
fn a_small_singular_value_survives_the_rotation() {
    let h = 1e-9;
    let mut s = vec![1.0, 0.0, 0.0, 1.0, h, 0.0];
    orthogonalize_rows(&mut s, 2, 3);
    let n2: Vec<f64> = s.as_chunks::<3>().0.iter().map(|r| dot(r, r)).collect();
    let small = n2[0].min(n2[1]);
    let want = h * h / 2.0;
    assert!((small - want).abs() <= 1e-6 * want, "{n2:?}");
}

/// A row of squared length below the least normal double is retired to
/// zero; one of exactly that length is kept.
#[test]
fn a_row_of_the_least_normal_squared_length_is_kept() {
    let at = (-511.0f64).exp2();
    assert_eq!(at * at, f64::MIN_POSITIVE);
    for (v, kept) in [(at, true), (at / 2.0, false)] {
        let mut s = vec![v, 0.0];
        orthogonalize_rows(&mut s, 1, 2);
        assert_eq!(s[0] == v, kept, "{v:e}: {s:?}");
        assert_eq!(s[0] == 0.0, !kept);
    }
}

/// The sweep counter counts: rows that need one rotation take a second,
/// clean sweep to show it.
#[test]
fn the_rotation_counts_its_sweeps() {
    SVD_SWEEPS.with(|c| c.set(0));
    let mut s = vec![1.0, 1.0, 1.0, 0.0];
    orthogonalize_rows(&mut s, 2, 2);
    assert_eq!(SVD_SWEEPS.with(std::cell::Cell::get), 2);
}

/// A small row beside a far longer one, so far apart that the rotation angle
/// is below `1 / 1e154` and its tangent is read as `1 / (2 zeta)`: the rows
/// come out orthogonal in one rotation, each still where it was.
#[test]
fn rows_of_very_different_lengths_are_made_orthogonal() {
    let a = 2e-154;
    let mut s = vec![a, a, 1e5, 0.0];
    SVD_SWEEPS.with(|c| c.set(0));
    orthogonalize_rows(&mut s, 2, 2);
    assert_eq!(SVD_SWEEPS.with(std::cell::Cell::get), 2);
    assert!((s[0] / a).abs() < 1e-9, "{s:?}");
    assert!((s[1] / a - 1.0).abs() < 1e-9, "{s:?}");
    assert!(
        (s[2] / 1e5 - 1.0).abs() < 1e-15 && s[3].abs() < 1e-9 * a,
        "{s:?}"
    );
}

/// A component the rows have not told apart from its neighbour is withheld
/// with that reason named, on the step and on the read without it.
#[test]
fn a_withheld_component_is_named_as_not_separated() {
    let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Svd)).unwrap();
    let step = m.step(&[1.0, 2.0, 3.0], &[], 1.0, 1.0);
    assert!(step.pred.iter().all(|v| v.is_nan()));
    assert_eq!(step.withheld, crate::Reason::NotSeparated);
    let read = m.predict_reported(&[1.0, 2.0, 3.0], &[], 1.0);
    assert_eq!(read.withheld, crate::Reason::NotSeparated);
}

/// A weight below the smallest normal double is a weight of 0; the smallest
/// normal double itself is not.
#[test]
fn a_subnormal_weight_is_a_weight_of_zero() {
    for (weight, seen) in [
        (f64::MIN_POSITIVE, f64::MIN_POSITIVE),
        (f64::MIN_POSITIVE / 2.0, 0.0),
    ] {
        let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Svd)).unwrap();
        m.step(&[1.0, 2.0, 3.0], &[], 1.0, weight);
        assert_eq!(m.n_eff(), seen, "{weight:e}");
    }
}

/// One change to a saved model's sums.
type Edit = fn(&mut StreamPca);

/// A restored state whose sums no stream writes is refused for each of them
/// alone: a negative weight, a mean that is not a number, a fourth moment
/// below 0.
#[test]
fn each_unwritten_sum_alone_is_refused() {
    let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Svd)).unwrap();
    for x in [[1.0, 2.0, 3.0], [2.0, -1.0, 0.5], [0.0, 4.0, 1.0]] {
        m.step(&x, &[], 1.0, 1.0);
    }
    assert!(StreamPca::restore(&m.state()).is_ok());
    let edits: [(&str, Edit); 3] = [
        ("weight", |m| m.moments.update(&[0.0; 3], -1.0, 1.0)),
        ("mean", |m| m.moments.update(&[f64::NAN; 3], 1.0, 1.0)),
        ("fourth", |m| m.fourth[0] = -1.0),
    ];
    for (what, edit) in edits {
        let mut bad = m.clone();
        edit(&mut bad);
        assert!(StreamPca::restore(&bad.state()).is_err(), "{what}");
    }
}

/// The model reports its shape: no targets, its features, and per component
/// a variance, a share, the loadings and a score.
#[test]
fn the_model_reports_its_shape() {
    let m = StreamPca::new(cfg(5, 2, PcaMethod::Svd)).unwrap();
    assert_eq!(OnlineModel::n_targets(&m), 0);
    assert_eq!(OnlineModel::n_features(&m), 5);
    assert_eq!(OnlineModel::n_outputs(&m), 2 * (5 + 3));
}

/// A row the rotation leaves at exactly its retirement floor, `(k eps)^2` of
/// its squared length at the start, is retired: the floor itself is rounding.
/// Two rows of length about 1 and `2 u` apart turn by 45 degrees, and
/// `u = sqrt(2) 2^-52` leaves one of squared length `2^-102` for `k = 2`,
/// whichever of the two it is.
#[test]
fn a_row_left_at_exactly_its_floor_is_retired() {
    let u = std::f64::consts::SQRT_2 * (-52.0f64).exp2();
    for (mut s, gone) in [([u, 1.0, u, -1.0], 1), ([u, 1.0, -u, 1.0], 0)] {
        orthogonalize_rows(&mut s, 2, 2);
        assert_eq!(&s[2 * gone..2 * gone + 2], &[0.0, 0.0], "{s:?}");
        let kept = &s[2 * (1 - gone)..2 * (1 - gone) + 2];
        assert!((dot(kept, kept) - 2.0).abs() < 1e-14, "{s:?}");
    }
}
