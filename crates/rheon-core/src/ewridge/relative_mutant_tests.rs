//! The variance-relative ridge against its definition from the raw rows: each
//! feature's penalty `ρ c_ii` (its centred variance, or its raw second moment
//! through the origin), solved by the oracle's LU, at widths on both sides of
//! the SIMD assembly's 8, with a constant column, over a subset of features
//! and with a prior to shrink toward.

use super::*;
use crate::oracle;

const RHO: f64 = 0.3;

fn cfg(k: usize, intercept: bool) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: k,
        n_targets: 2,
        fit_intercept: intercept,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![RHO],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

type Row = (Vec<f64>, [f64; 2], f64);

/// Rows of `k` features of unlike scales and correlated neighbours, two
/// targets and weights; feature `constant` held at 3 where given.
fn rows(k: usize, constant: Option<usize>) -> Vec<Row> {
    let mut s = 7u64 + k as u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64 - 0.5
    };
    (0..60)
        .map(|_| {
            let mut x: Vec<f64> = (0..k).map(|_| u()).collect();
            for i in 1..k {
                x[i] += 0.5 * x[i - 1];
            }
            for (i, v) in x.iter_mut().enumerate() {
                *v = 0.5 + *v * (1.0 + i as f64);
            }
            if let Some(c) = constant {
                x[c] = 3.0;
            }
            let y0 = 1.0 + x.iter().sum::<f64>() * 0.2 + u();
            let y1 = x[0] - x[k - 1] + u();
            (x, [y0, y1], 1.5 + u())
        })
        .collect()
}

/// The coefficients by the definition, over features `set`: `(C + ρ diag C) β
/// = c` about the weighted means with an intercept, or `(M + ρ diag M) β = r +
/// ρ diag M β₀` through the origin; a feature whose `C_ii` is 0 takes 0.
fn want(
    rows: &[Row],
    k: usize,
    set: &[usize],
    intercept: bool,
    t: usize,
    prior: &[f64],
) -> Vec<f64> {
    let total: f64 = rows.iter().map(|r| r.2).sum();
    let mean = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| r.2 * f(r)).sum::<f64>() / total;
    let centre: Vec<f64> = (0..k)
        .map(|a| if intercept { mean(&|r| r.0[a]) } else { 0.0 })
        .collect();
    let y0 = if intercept { mean(&|r| r.1[t]) } else { 0.0 };
    let moment = |a: usize, b: usize| mean(&|r| (r.0[a] - centre[a]) * (r.0[b] - centre[b]));
    let kept: Vec<usize> = set
        .iter()
        .copied()
        .filter(|&a| moment(a, a) > 1e-12)
        .collect();
    let n = kept.len();
    let a: Vec<f64> = (0..n * n)
        .map(|ij| {
            let (i, j) = (ij / n, ij % n);
            let m = moment(kept[i], kept[j]);
            if i == j { m * (1.0 + RHO) } else { m }
        })
        .collect();
    let b: Vec<f64> = kept
        .iter()
        .map(|&a| {
            let c = mean(&|r| (r.0[a] - centre[a]) * (r.1[t] - y0));
            c + RHO * moment(a, a) * prior.get(a).copied().unwrap_or(0.0)
        })
        .collect();
    let x = oracle::solve(&a, &b);
    let off = usize::from(intercept);
    let mut beta = vec![0.0; k + off];
    for (i, &a) in kept.iter().enumerate() {
        beta[off + a] = x[i];
    }
    if intercept {
        beta[0] = y0
            - kept
                .iter()
                .enumerate()
                .map(|(i, &a)| centre[a] * x[i])
                .sum::<f64>();
    }
    beta
}

fn fit(cfg: EwRidgeCfg, rows: &[Row]) -> EwRidge {
    let mut m = EwRidge::new(cfg).unwrap();
    m.set_ridge_relative(true).unwrap();
    for (x, y, w) in rows {
        m.step(x, &[Some(y[0]), Some(y[1])], 1.0, *w);
    }
    m
}

fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-9 * w.abs().max(1.0),
            "{what} {i}: {g} vs {w}"
        );
    }
}

/// Every feature, at widths below the SIMD assembly and past it (with a tail
/// of each length), with and without an intercept, and with a constant column
/// in the middle.
#[test]
fn the_relative_ridge_is_its_definition_at_every_width() {
    for k in [2usize, 7, 8, 9, 10, 11, 13] {
        for intercept in [true, false] {
            for constant in [None, Some(k / 2)] {
                let data = rows(k, constant);
                let m = fit(cfg(k, intercept), &data);
                let all: Vec<usize> = (0..k).collect();
                for t in 0..2 {
                    let what = format!("k {k} intercept {intercept} constant {constant:?} t {t}");
                    let want = if !intercept && constant.is_some() {
                        // Through the origin a column held at 3 is no
                        // constant: its second moment is 9.
                        want(&data, k, &all, false, t, &[])
                    } else {
                        want(&data, k, &all, intercept, t, &[])
                    };
                    close(&m.coefficients().unwrap()[t], &want, &what);
                }
                assert!(m.ridge_relative());
            }
        }
    }
}

/// A feature set is the fit over its columns alone, and a zero column through
/// the origin takes no coefficient.
#[test]
fn a_feature_set_and_a_zero_column_are_their_definitions() {
    let k = 10;
    let set = vec![1usize, 3, 4, 7, 9];
    for intercept in [true, false] {
        let data = rows(k, Some(4));
        let mut c = cfg(k, intercept);
        c.feature_sets = vec![
            ("some".into(), set.clone()),
            ("all".into(), (0..k).collect()),
        ];
        let m = fit(c, &data);
        let beta = m.coefficients().unwrap();
        let all: Vec<usize> = (0..k).collect();
        for t in 0..2 {
            let what = format!("intercept {intercept} t {t}");
            close(
                &beta[t * 2],
                &want(&data, k, &set, intercept, t, &[]),
                &what,
            );
            close(
                &beta[t * 2 + 1],
                &want(&data, k, &all, intercept, t, &[]),
                &what,
            );
        }
    }
    let mut data = rows(k, None);
    for r in &mut data {
        r.0[2] = 0.0;
    }
    let m = fit(cfg(k, false), &data);
    let all: Vec<usize> = (0..k).collect();
    close(
        &m.coefficients().unwrap()[0],
        &want(&data, k, &all, false, 0, &[]),
        "zero column",
    );
    // Every column 0: no coefficient at all.
    for r in &mut data {
        r.0.iter_mut().for_each(|v| *v = 0.0);
    }
    let m = fit(cfg(k, false), &data);
    assert_eq!(m.coefficients().unwrap()[1], vec![0.0; k]);
}

/// Through the origin a prior is shrunk toward with each feature's own
/// penalty.
#[test]
fn a_prior_through_the_origin_is_weighed_by_each_features_penalty() {
    let k = 4;
    let data = rows(k, None);
    let prior = [2.0, -1.0, 0.5, 3.0];
    let mut c = cfg(k, false);
    c.coef_prior = Some(vec![prior.to_vec(), vec![0.0; k]]);
    let m = fit(c, &data);
    let all: Vec<usize> = (0..k).collect();
    close(
        &m.coefficients().unwrap()[0],
        &want(&data, k, &all, false, 0, &prior),
        "prior",
    );
    close(
        &m.coefficients().unwrap()[1],
        &want(&data, k, &all, false, 1, &[]),
        "no prior",
    );
}

/// The relative ridge wants one finite ridge above 0 on unscaled features
/// with the mean-form ridge and no evidence.
#[test]
fn the_relative_ridge_is_refused_where_it_has_no_meaning() {
    let refused = |edit: fn(&mut EwRidgeCfg)| {
        let mut c = cfg(2, true);
        edit(&mut c);
        let mut m = EwRidge::new(c).unwrap();
        let on = m.set_ridge_relative(true);
        assert_eq!(m.ridge_relative(), on.is_ok());
        assert!(m.set_ridge_relative(false).is_ok());
        on.err()
    };
    assert_eq!(refused(|_| {}), None);
    let says = |e: Option<String>, what: &str| {
        let e = e.expect(what);
        assert!(e.contains(what), "{e}");
    };
    says(refused(|c| c.standardize = true), "standardize=True");
    says(refused(|c| c.ridge_scale = true), "ridge_scale=\"sum\"");
    says(
        refused(|c| {
            c.ridge = vec![0.0];
            c.evidence = Some(EvidenceCfg::ml2());
        }),
        "evidence=True",
    );
    says(refused(|c| c.ridge = vec![0.0]), "positive ridge_factor");
    says(
        refused(|c| c.ridge = vec![0.1, 0.2]),
        "positive ridge_factor",
    );
}

/// Through the origin a column of zeros is a direction the fit leaves open:
/// a row off 0 in it is not identified, whatever its other features, and one
/// on it is; without such a column every row is.
#[test]
fn a_row_off_a_zero_column_is_not_identified() {
    let k = 3;
    for zero in [Some(1usize), None] {
        let mut data = rows(k, None);
        if let Some(z) = zero {
            for r in &mut data {
                r.0[z] = 0.0;
            }
        }
        let mut m = EwRidge::new(cfg(k, false)).unwrap();
        m.set_ridge_relative(true).unwrap();
        m.set_identify_limit(Some(100.0));
        for (x, y, w) in &data {
            m.step(x, &[Some(y[0]), Some(y[1])], 1.0, *w);
        }
        let read = |x: &[f64]| {
            let mut out = Vec::new();
            assert!(m.row_identification_into(x, &mut out, f64::NEG_INFINITY));
            out[0]
        };
        assert!(read(&[0.4, 0.0, -0.2]).is_finite(), "{zero:?}");
        assert_eq!(
            read(&[0.4, 0.3, -0.2]).is_finite(),
            zero.is_none(),
            "{zero:?}"
        );
    }
}
