//! The fit's penalty in the bread (review 1211, LIN-02): `(B + P)⁻¹ M (B +
//! P)⁻¹` against its definition by faer's LU (`crate::oracle`), in the
//! features' own units, with a penalty on the slopes alone and with one on
//! the intercept too, which in the frame the sums are kept in (about the
//! first row) is not diagonal.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// Rows of two features far from 0 (levels 30 and -7), and an error.
fn rows(n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    let mut st = seed;
    (0..n)
        .map(|_| {
            let x = vec![30.0 + lcg(&mut st), -7.0 + 2.0 * lcg(&mut st)];
            let e = lcg(&mut st) * (1.0 + x[0].abs() / 30.0);
            (x, e)
        })
        .collect()
}

/// `sqrt(diag((B + P)⁻¹ M (B + P)⁻¹))` over `z = [1, x]` in raw units.
fn definition(rows: &[(Vec<f64>, f64)], pen: &[f64]) -> Vec<f64> {
    let d = 3;
    let (mut b, mut m) = (vec![0.0; d * d], vec![0.0; d * d]);
    for (x, e) in rows {
        let z = [1.0, x[0], x[1]];
        for i in 0..d {
            for j in 0..d {
                b[i * d + j] += z[i] * z[j];
                m[i * d + j] += e * e * z[i] * z[j];
            }
        }
    }
    for i in 0..d {
        b[i * d + i] += pen[i];
    }
    let x = crate::oracle::solve_columns(&b, &m, d);
    let xt: Vec<f64> = (0..d * d).map(|n| x[(n % d) * d + n / d]).collect();
    let v = crate::oracle::solve_columns(&b, &xt, d);
    (0..d).map(|i| v[i * d + i].sqrt()).collect()
}

#[test]
fn the_penalty_is_added_to_the_bread_in_the_features_own_units() {
    let rows = rows(400, 1211);
    let mut s = Sandwich::new(2, true, 0);
    for (x, e) in &rows {
        s.update(x, *e, 1.0, 1.0);
    }
    for pen in [[0.0, 40.0, 4.0], [25.0, 40.0, 4.0], [0.0, 0.0, 0.0]] {
        let got = s
            .standard_errors_penalized(&[0, 1], false, Some((&pen).into()))
            .unwrap();
        let want = definition(&rows, &pen);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-9 * w,
                "{pen:?}, coefficient {i}: {g} against {w}"
            );
        }
    }
    // No penalty is the unpenalized read, to the bit.
    assert_eq!(
        s.standard_errors_penalized(&[0, 1], true, Some((&[0.0; 3]).into())),
        s.standard_errors(&[0, 1], true)
    );
}

#[test]
fn a_bread_that_does_not_factor_does_under_a_penalty() {
    // The two features one column twice: `B` is singular, `B + P` is not.
    let rows: Vec<(Vec<f64>, f64)> = rows(200, 7)
        .into_iter()
        .map(|(x, e)| (vec![x[0], x[0]], e))
        .collect();
    let mut s = Sandwich::new(2, true, 0);
    for (x, e) in &rows {
        s.update(x, *e, 1.0, 1.0);
    }
    // Unpenalized, the factor drops the repeated column and reads its
    // coefficient as exact.
    let bare = s.standard_errors(&[0, 1], false).unwrap();
    assert!(bare.contains(&0.0), "{bare:?}");
    let se = s
        .standard_errors_penalized(&[0, 1], false, Some((&[0.0, 5.0, 5.0]).into()))
        .unwrap();
    assert!(se.iter().all(|v| v.is_finite() && *v > 0.0), "{se:?}");
}

/// A coefficient held by an infinite penalty has no error, and the others'
/// are the fit's without it, to the bit: with and without lags, and of each
/// kind that counts the coefficients.
#[test]
fn a_held_coefficient_is_left_out_of_the_bread() {
    let mut rows = rows(300, 90);
    // A copy of the first feature, whose bread is singular to rounding.
    for (x, _) in &mut rows {
        *x = vec![x[0], 1.7 * x[0], x[1]];
    }
    let mut s = Sandwich::new(3, true, 2);
    for (x, e) in &rows {
        s.update(x, *e, 1.0, 1.0);
    }
    let pen = [0.0, 0.0, f64::INFINITY, 0.0];
    let all = [0, 1, 2];
    let bits = |v: Option<Vec<f64>>| v.map(|v| v.iter().map(|e| e.to_bits()).collect::<Vec<_>>());
    for hac in [false, true] {
        let got = s.standard_errors_penalized(&all, hac, Some((&pen).into()));
        let v = got.clone().unwrap();
        assert!(
            v[2].is_nan() && [v[0], v[1], v[3]].iter().all(|e| *e > 0.0),
            "{v:?}"
        );
        assert_eq!(bits(got), bits(s.standard_errors(&[0, 2], hac)));
    }
    let (plain, lagged) = s.standard_errors_both(&all, true, Some((&pen).into()));
    assert_eq!(bits(plain), bits(s.standard_errors(&[0, 2], false)));
    assert_eq!(bits(lagged), bits(s.standard_errors(&[0, 2], true)));
    let hc0 = RobustSeType::Hc0;
    assert_eq!(
        bits(s.standard_errors_of_penalized(&all, hc0, Some((&pen).into()))),
        bits(s.standard_errors_of(&[0, 2], hc0))
    );
    // Every feature held: the intercept's error alone.
    let pen = [0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY];
    let v = s
        .standard_errors_penalized(&all, false, Some((&pen).into()))
        .unwrap();
    assert!(v[0] > 0.0 && v[1..].iter().all(|e| e.is_nan()), "{v:?}");
}

/// The weight sum is kept beside the bread where asked, at its decay; with
/// an intercept and a plain bread it is the bread's first entry, to the bit.
#[test]
fn the_weight_sum_is_the_breads_rows_at_its_decay() {
    let rows = rows(50, 3);
    let mut kept = Sandwich::new(2, false, 0).with_cover().with_weight_sum();
    let mut plain = Sandwich::new(2, true, 0).with_cover();
    let mut want = 0.0;
    for (t, (x, e)) in rows.iter().enumerate() {
        let (lam, w) = (0.97, 0.5 + (t % 3) as f64);
        kept.update_scored_ready(x, *e, 1.0, lam, w, 1.0, true);
        plain.update_scored_ready(x, *e, 1.0, lam, w, 1.0, true);
        want = want * lam + w;
    }
    assert_eq!(kept.weight_sum(true), Some(want));
    assert_eq!(plain.weight_sum(true), Some(want));
    assert_eq!(plain.weight_sum(false), None);
    assert_eq!(
        Sandwich::new(2, false, 0).with_cover().weight_sum(true),
        None
    );
}

/// LRV-01: under a quantile sandwich, `pen` enters `B + P` directly in Gram
/// units (without dividing by residual density `f`), so covariance is
/// `(B + P)⁻¹ M (B + P)⁻¹ / f²` and scales linearly with target units `y -> c y`.
#[test]
fn quantile_penalty_enters_gram_directly_and_is_target_scale_equivariant() {
    let data = rows(500, 4242);
    let run = |scale: f64, pen: &[f64]| {
        let mut s = Sandwich::new(2, true, 0).with_quantile(0.5);
        for (x, e) in &data {
            s.update_quantile(x, e * scale, e * scale, 1.0, 1.0);
        }
        s.standard_errors_penalized(&[0, 1], false, Some(pen.into()))
            .expect("ready quantile sandwich")
    };
    let pen = [0.0, 150.0, 150.0];
    let se1 = run(1.0, &pen);
    let se100 = run(100.0, &pen);
    for (a, b) in se1.iter().zip(&se100) {
        // MAD log-histogram bin rounding on scaling by 100 is ~4e-6 relative;
        // before LRV-01, dividing `pen` by `f` broke scaling by ~100x.
        assert!(
            (b / a - 100.0).abs() <= 1e-4 * 100.0,
            "target-scale equivariance broken: se1={se1:?}, se100={se100:?}"
        );
    }
    // Check `Robust::bread_penalty_into` returns `ridge * w * d2` with no `/ band`
    // division for quantile, matching `huber`.
    use crate::{Decay, HuberNorm, HuberScale, OnlineModel, Robust, RobustCfg, RobustLoss};
    let make = |loss| {
        let mut m = Robust::new(RobustCfg {
            n_features: 2,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            loss,
            ridge: 0.25,
            standardize: false,
            min_weight: 0.0,
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            quantile_eps: 0.2,
            huber_scale: HuberScale::Mad,
            huber_scale_decay: None,
            feature_sets: Vec::new(),
            ridge_scale: false,
            emit_scale: false,
            refit_rows: 0,
            mad_anchor: true,
            min_weight_holds_learning: false,
            refit_clock: None,
            max_state_bytes: None,
            norm: HuberNorm::Huber,
        })
        .unwrap();
        for (i, (x, e)) in data.iter().take(60).enumerate() {
            m.step(
                x,
                &[Some(1.0 + x[0] + e)],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
        m
    };
    let qm = make(RobustLoss::Quantile { tau: 0.5 });
    let mut pen_q = Vec::new();
    assert!(qm.bread_penalty_into(0, 60.0, &mut pen_q));
    assert_eq!(pen_q, vec![0.0, 0.25 * 60.0, 0.25 * 60.0]);
}

/// A refined fit's covariance is `R M R'`, `R = A⁻¹ + A⁻¹PA⁻¹` with `A = B +
/// P`, solved here by faer's LU as it is written: where the rows hold the
/// coefficients, where the penalty does, and in between, in every read.
#[test]
fn a_refined_fits_errors_are_its_own_maps() {
    let mut rows = rows(400, 1089);
    for (x, _) in &mut rows {
        // Nearly one column twice, so the penalty decides their difference.
        x[1] = x[0] + 0.05 * x[1];
    }
    let mut s = Sandwich::new(2, true, 0);
    for (x, e) in &rows {
        s.update(x, *e, 1.0, 1.0);
    }
    let d = 3;
    let (mut b, mut m) = (vec![0.0; d * d], vec![0.0; d * d]);
    for (x, e) in &rows {
        let z = [1.0, x[0], x[1]];
        for i in 0..d {
            for j in 0..d {
                b[i * d + j] += z[i] * z[j];
                m[i * d + j] += e * e * z[i] * z[j];
            }
        }
    }
    for size in [1e-3, 1.0, 1e3] {
        let pen = [0.0, size, 2.0 * size];
        let mut a = b.clone();
        (0..d).for_each(|i| a[i * d + i] += pen[i]);
        // `R v`, a column at a time.
        let map = |v: &[f64]| {
            let first = crate::oracle::solve(&a, v);
            let held: Vec<f64> = first.iter().zip(&pen).map(|(f, p)| f * p).collect();
            let second = crate::oracle::solve(&a, &held);
            first
                .iter()
                .zip(second)
                .map(|(f, s)| f + s)
                .collect::<Vec<f64>>()
        };
        let col = |m: &[f64], j: usize| (0..d).map(|i| m[i * d + j]).collect::<Vec<f64>>();
        // `M` is symmetric, so the rows of `(R M)'` are its columns mapped.
        let rm: Vec<f64> = (0..d).flat_map(|j| map(&col(&m, j))).collect();
        let want: Vec<f64> = (0..d).map(|i| map(&col(&rm, i))[i].sqrt()).collect();
        let pen = crate::Penalty {
            diag: &pen,
            refined: true,
        };
        let got = s
            .standard_errors_penalized(&[0, 1], false, Some(pen))
            .unwrap();
        for (g, w) in got.iter().zip(&want) {
            // The definition's sums are about 0, and round by more than the
            // sandwich's, about the features' origin.
            assert!((g - w).abs() <= 1e-8 * w, "{size}: {got:?} {want:?}");
        }
        let (both, _) = s.standard_errors_both(&[0, 1], false, Some(pen));
        assert_eq!(both.unwrap(), got);
        let of = s.standard_errors_of_penalized(&[0, 1], RobustSeType::Hc0, Some(pen));
        assert_eq!(of.unwrap(), got);
        // It is not the fit's that holds the penalty back whole.
        let plain = crate::Penalty {
            refined: false,
            ..pen
        };
        let plain = s
            .standard_errors_penalized(&[0, 1], false, Some(plain))
            .unwrap();
        assert_eq!(size < 1.0, (plain[1] / got[1] - 1.0).abs() < 1e-2, "{size}");
    }
}
