//! `ewridge`'s evidence solve against its definition from the raw rows: the
//! fixed point's equations at the `(α, λ)` the model holds, its coefficients,
//! degrees of freedom, data shares and predictive spread, computed with the
//! oracle's LU.

use super::*;
use crate::oracle;

/// A row: features, targets and weight.
type Row = (Vec<f64>, Vec<Option<f64>>, f64);

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64 - 0.5
}

/// `n` rows of three features about 1, 2 and 3, each of the targets a
/// combination of them plus noise; weights 0.5 to 2.
fn rows(n: usize, targets: usize, seed: u64) -> Vec<Row> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..3).map(|a| 1.0 + a as f64 + 2.0 * lcg(&mut s)).collect();
            let y = (0..targets)
                .map(|t| {
                    let fit: f64 = x
                        .iter()
                        .enumerate()
                        .map(|(a, v)| (a as f64 - 1.0 + t as f64) * v)
                        .sum();
                    Some(0.5 + fit + 0.8 * lcg(&mut s))
                })
                .collect();
            (x, y, 1.25 + 1.5 * lcg(&mut s))
        })
        .collect()
}

fn cfg(
    k: usize,
    targets: usize,
    intercept: bool,
    standardize: bool,
    ev: EvidenceCfg,
) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: k,
        n_targets: targets,
        fit_intercept: intercept,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![0.0],
        feature_sets: vec![],
        standardize,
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
        evidence: Some(ev),
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

/// The weighted mean of `f` over the rows target `t` has, or over all rows.
fn mean(rows: &[Row], of: Option<usize>, f: impl Fn(&Row) -> f64) -> f64 {
    let held = || {
        rows.iter()
            .filter(move |r| of.is_none_or(|t| r.1[t].is_some()))
    };
    held().map(|r| r.2 * f(r)).sum::<f64>() / held().map(|r| r.2).sum::<f64>()
}

/// Kish's size of the rows target `t` has.
fn kish(rows: &[Row], t: usize) -> f64 {
    let w = || rows.iter().filter(move |r| r.1[t].is_some()).map(|r| r.2);
    w().sum::<f64>().powi(2) / w().map(|w| w * w).sum::<f64>()
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-7 * want.abs().max(1.0),
        "{what}: {got} vs {want}"
    );
}

/// Every number the model holds for each target is its definition's over
/// `rows`: `kept` the features in the system, `ev` the hyperpriors, `gram`
/// the rows the Gram is over (`None`: all of them, else target `t`'s).
fn check(
    model: &EwRidge,
    rows: &[Row],
    kept: &[usize],
    ev: EvidenceCfg,
    own_gram: bool,
    what: &str,
) {
    let cfg = &model.cfg;
    let intercept = cfg.fit_intercept;
    let k_total = cfg.n_features + usize::from(intercept);
    let off = usize::from(intercept);
    let kk = kept.len();
    let state = model.evidence.as_ref().expect("evidence on");
    for t in 0..cfg.n_targets {
        let what = format!("{what} target {t}");
        let gram_of = own_gram.then_some(t);
        let slot = state.slots[t].as_ref().expect("solved");
        let beta = &model.coefficients().expect("a fit")[t];
        let n = kish(rows, t);
        close(slot.n, n, &format!("{what} n"));
        // The Gram's columns, centred and scaled as the fit reads them.
        let m: Vec<f64> = kept
            .iter()
            .map(|&a| mean(rows, gram_of, |r| r.0[a]))
            .collect();
        let scale: Vec<f64> = kept
            .iter()
            .zip(&m)
            .map(|(&a, &m)| {
                if !cfg.standardize {
                    1.0
                } else if intercept {
                    mean(rows, gram_of, |r| (r.0[a] - m).powi(2)).sqrt()
                } else {
                    mean(rows, gram_of, |r| r.0[a] * r.0[a]).sqrt()
                }
            })
            .collect();
        let gram: Vec<f64> = (0..kk * kk)
            .map(|ij| {
                let (i, j) = (ij / kk, ij % kk);
                let (ci, cj) = if intercept { (m[i], m[j]) } else { (0.0, 0.0) };
                mean(rows, gram_of, |r| (r.0[kept[i]] - ci) * (r.0[kept[j]] - cj))
                    / (scale[i] * scale[j])
            })
            .collect();
        // The target's side over its own rows, at its own means.
        let y = |r: &Row| r.1[t].unwrap_or(0.0);
        let my = mean(rows, Some(t), y);
        let mj: Vec<f64> = kept
            .iter()
            .map(|&a| mean(rows, Some(t), |r| r.0[a]))
            .collect();
        let xy: Vec<f64> = (0..kk)
            .map(|i| {
                let (ci, cy) = if intercept { (mj[i], my) } else { (0.0, 0.0) };
                n * mean(rows, Some(t), |r| (r.0[kept[i]] - ci) * (y(r) - cy)) / scale[i]
            })
            .collect();
        let yy = n * mean(rows, Some(t), |r| {
            (y(r) - if intercept { my } else { 0.0 }).powi(2)
        });
        let (alpha, lambda) = (slot.alpha, slot.lambda);
        assert!(alpha > 0.0 && lambda > 0.0, "{what}: {alpha} {lambda}");
        // `A = α n C + λ I`, its inverse the posterior covariance.
        let a_mat: Vec<f64> = (0..kk * kk)
            .map(|ij| alpha * n * gram[ij] + if ij / kk == ij % kk { lambda } else { 0.0 })
            .collect();
        let sigma = oracle::inverse(&a_mat);
        let axy: Vec<f64> = xy.iter().map(|v| alpha * v).collect();
        let coef = oracle::solve(&a_mat, &axy);
        for (i, &a) in kept.iter().enumerate() {
            close(
                beta[off + a],
                coef[i] / scale[i],
                &format!("{what} beta {a}"),
            );
        }
        for a in (0..cfg.n_features).filter(|a| !kept.contains(a)) {
            assert_eq!(beta[off + a], 0.0, "{what} dropped {a}");
        }
        if intercept {
            let b0 = my
                - kept
                    .iter()
                    .enumerate()
                    .map(|(i, &a)| mj[i] * beta[off + a])
                    .sum::<f64>();
            close(beta[0], b0, &format!("{what} intercept"));
        }
        // γ, the data's share of each coefficient, and the degrees of freedom.
        let share: Vec<f64> = (0..kk)
            .map(|i| {
                (0..kk)
                    .map(|j| sigma[i * kk + j] * alpha * n * gram[j * kk + i])
                    .sum()
            })
            .collect();
        let gamma: f64 = share.iter().sum();
        close(
            model.ready.edf[t],
            gamma + off as f64,
            &format!("{what} edf"),
        );
        for (i, &a) in kept.iter().enumerate() {
            close(
                model.ready.support[t][off + a],
                share[i],
                &format!("{what} share {a}"),
            );
        }
        for a in (0..cfg.n_features).filter(|a| !kept.contains(a)) {
            assert_eq!(model.ready.support[t][off + a], 0.0, "{what} share {a}");
        }
        assert_eq!(model.ready.support[t].len(), k_total);
        // The fixed point's two equations.
        let norm2: f64 = coef.iter().map(|c| c * c).sum();
        let fit_xy: f64 = coef.iter().zip(&xy).map(|(c, v)| c * v).sum();
        let fit_sq: f64 = (0..kk)
            .map(|i| {
                (0..kk)
                    .map(|j| coef[i] * n * gram[i * kk + j] * coef[j])
                    .sum::<f64>()
            })
            .sum();
        let sse = yy - (2.0 * fit_xy - fit_sq);
        close(
            (gamma + 2.0 * ev.lambda_1) / (norm2 + 2.0 * ev.lambda_2),
            lambda,
            &format!("{what} lambda"),
        );
        close(
            (n - off as f64 - gamma + 2.0 * ev.alpha_1) / (sse + 2.0 * ev.alpha_2),
            alpha,
            &format!("{what} alpha"),
        );
        // The stored covariance, and what a new row's prediction reads of it.
        assert_eq!(
            slot.z,
            kept.iter().map(|&a| off + a).collect::<Vec<_>>(),
            "{what}"
        );
        for i in 0..kk {
            for j in 0..=i {
                close(
                    slot.sigma.packed()[i * (i + 1) / 2 + j],
                    sigma[i * kk + j],
                    &format!("{what} sigma {i},{j}"),
                );
            }
            close(slot.s[i], scale[i], &format!("{what} scale {i}"));
            close(
                slot.mean[i],
                if intercept { mj[i] } else { 0.0 },
                &format!("{what} mean {i}"),
            );
        }
        assert_eq!(slot.centred, intercept, "{what}");
        let at = [0.3, 2.9, 2.2];
        let u: Vec<f64> = (0..kk)
            .map(|i| (at[kept[i]] - if intercept { mj[i] } else { 0.0 }) / scale[i])
            .collect();
        let quad: f64 = (0..kk * kk)
            .map(|ij| u[ij / kk] * sigma[ij] * u[ij % kk])
            .sum();
        let level = if intercept { 1.0 / n } else { 0.0 };
        let want = ((1.0 + level) / alpha + quad).sqrt();
        let mut probe = model.clone();
        let step = probe.step(&at, &vec![None; cfg.n_targets], 0.0, 0.0);
        let Some(crate::Extra::EwRidge { pred_std }) = step.extra else {
            panic!("{what}: no pred_std");
        };
        close(pred_std[t], want, &format!("{what} pred_std"));
    }
}

fn run(cfg: EwRidgeCfg, rows: &[Row]) -> EwRidge {
    let mut m = EwRidge::new(cfg).unwrap();
    for (x, y, w) in rows {
        m.step(x, y, 1.0, *w);
    }
    m
}

/// Unequal hyperpriors, so that no two stand in for each other.
const PRIORS: EvidenceCfg = EvidenceCfg {
    alpha_1: 0.5,
    alpha_2: 0.7,
    lambda_1: 0.3,
    lambda_2: 0.2,
};

/// With and without an intercept, standardized or not, under no hyperprior
/// and under unequal ones, everything the solve holds is its definition's.
#[test]
fn the_evidence_solve_is_its_definition_from_the_rows() {
    let data = rows(60, 2, 5);
    for intercept in [true, false] {
        for standardize in [false, true] {
            for ev in [EvidenceCfg::ml2(), PRIORS] {
                let m = run(cfg(3, 2, intercept, standardize, ev), &data);
                let what = format!("intercept {intercept} standardize {standardize} {ev:?}");
                check(&m, &data, &[0, 1, 2], ev, false, &what);
            }
        }
    }
}

/// A feature with no spread is left out of a standardized fit (about its mean
/// with an intercept, about 0 without), with no coefficient and no share.
#[test]
fn a_feature_without_spread_is_left_out_of_a_standardized_fit() {
    for (intercept, constant) in [(true, 2.5), (false, 0.0)] {
        let mut data = rows(60, 1, 7);
        for r in &mut data {
            r.0[1] = constant;
        }
        let m = run(cfg(3, 1, intercept, true, PRIORS), &data);
        check(
            &m,
            &data,
            &[0, 2],
            PRIORS,
            false,
            &format!("intercept {intercept}"),
        );
    }
}

/// Under pairwise gaps each target reads its own rows' size, means and
/// cross-moments, and every row's Gram.
#[test]
fn under_pairwise_gaps_each_target_reads_its_own_rows() {
    let mut data = rows(80, 2, 9);
    for (i, r) in data.iter_mut().enumerate() {
        if i % 3 == 0 {
            r.1[0] = None;
        }
        if i % 4 == 1 {
            r.1[1] = None;
        }
    }
    for intercept in [true, false] {
        for standardize in [false, true] {
            let mut c = cfg(3, 2, intercept, standardize, PRIORS);
            c.target_gaps = TargetGaps::Pairwise;
            let m = run(c, &data);
            let what = format!("pairwise intercept {intercept} standardize {standardize}");
            check(&m, &data, &[0, 1, 2], PRIORS, false, &what);
        }
    }
}

/// With no feature left in the system the fit is the target's mean (nothing
/// through the origin), the noise's precision `(n − c + 2α₁) / (yᵀy + 2α₂)`,
/// held finite at a target with no spread.
#[test]
fn with_no_feature_left_the_fit_is_the_level_alone() {
    for intercept in [true, false] {
        let mut data = rows(30, 1, 11);
        for r in &mut data {
            r.0 = if intercept {
                vec![1.0, 2.0, 3.0]
            } else {
                vec![0.0; 3]
            };
        }
        let c = usize::from(intercept) as f64;
        for ev in [EvidenceCfg::ml2(), PRIORS] {
            let m = run(cfg(3, 1, intercept, true, ev), &data);
            let n = kish(&data, 0);
            let my = mean(&data, Some(0), |r| r.1[0].unwrap());
            let centre = if intercept { my } else { 0.0 };
            let yy = n * mean(&data, Some(0), |r| (r.1[0].unwrap() - centre).powi(2));
            let slot = m.evidence.as_ref().unwrap().slots[0].as_ref().unwrap();
            close(
                slot.alpha,
                (n - c + 2.0 * ev.alpha_1) / (yy + 2.0 * ev.alpha_2),
                "alpha",
            );
            assert_eq!(slot.lambda, 1.0);
            assert!(slot.z.is_empty() && slot.s.is_empty() && slot.mean.is_empty());
            assert_eq!(slot.centred, intercept);
            close(slot.n, n, "n");
            let beta = &m.coefficients().unwrap()[0];
            if intercept {
                close(beta[0], my, "level");
            }
            assert!(beta[usize::from(intercept)..].iter().all(|&b| b == 0.0));
            assert_eq!(m.ready.edf[0], c);
            assert!(
                m.ready.support[0][usize::from(intercept)..]
                    .iter()
                    .all(|&s| s == 0.0)
            );
        }
    }
    // A target with no spread at all, no hyperprior: `(n − 1) / ε`, under 1e30.
    let mut flat = rows(30, 1, 13);
    for r in &mut flat {
        r.0 = vec![1.0, 2.0, 3.0];
        r.1 = vec![Some(4.0)];
    }
    let m = run(cfg(3, 1, true, true, EvidenceCfg::ml2()), &flat);
    let slot = m.evidence.as_ref().unwrap().slots[0].as_ref().unwrap();
    let want = (kish(&flat, 0) - 1.0) / f64::EPSILON;
    close(slot.alpha / want, 1.0, "flat alpha");
}

/// Rows that leave the noise no degree of freedom keep the fit and withhold
/// the noise's precision, and with it the predictive spread.
#[test]
fn without_a_degree_of_freedom_the_noise_is_withheld() {
    let data = rows(1, 1, 15);
    let mut m = run(cfg(3, 1, true, false, EvidenceCfg::ml2()), &data);
    let slot = m.evidence.as_ref().unwrap().slots[0].as_ref().unwrap();
    assert!(slot.alpha.is_nan(), "{}", slot.alpha);
    assert!(m.coefficients().unwrap()[0].iter().all(|b| b.is_finite()));
    let step = m.step(&[0.0; 3], &[None], 0.0, 0.0);
    let Some(crate::Extra::EwRidge { pred_std }) = step.extra else {
        panic!("no pred_std");
    };
    assert!(pred_std[0].is_nan());
}

/// A target that stops reporting under pairwise gaps decays until its weight
/// leaves the normal doubles, where Kish's size reads 0: it is not solved,
/// while the target still reporting is.
#[test]
fn a_target_with_no_size_left_is_not_solved() {
    let data = rows(20, 2, 17);
    let mut c = cfg(3, 2, true, false, EvidenceCfg::ml2());
    c.target_gaps = TargetGaps::Pairwise;
    c.decay = Decay::Halflife(1.0);
    let mut m = run(c, &data);
    assert!(m.coefficients().unwrap()[1].iter().all(|b| b.is_finite()));
    let (x, y, w) = &data[0];
    m.step(x, &[y[0], None], 1023.0, *w);
    m.step(x, &[y[0], None], 1.0, *w);
    let held = m.acc.wj[1];
    assert!(held > 0.0 && held < f64::MIN_POSITIVE, "{held:e}");
    let beta = m.coefficients().unwrap();
    assert!(beta[1].iter().all(|b| b.is_nan()), "{:?}", beta[1]);
    assert!(beta[0].iter().all(|b| b.is_finite()), "{:?}", beta[0]);
}

/// The noise's precision is read where `n − c − γ + 2α₁` is above 0 and
/// withheld otherwise: two unequal rows through the origin (`n` just above 1,
/// the data's `γ` above it), and one row (`n − c = 0`) with `α₁` above 0.
#[test]
fn the_noise_is_read_exactly_where_a_degree_of_freedom_is_left() {
    // Two unequal rows of two unlike directions through the origin: the
    // data settles both (`γ` near 2) on a size of 1.2 rows. The targets'
    // spread is small beside their level, so `α` starts high.
    let two: Vec<Row> = vec![
        (vec![5.0, 0.0, 0.0], vec![Some(1.0)], 1.0),
        (vec![0.0, 5.0, 0.0], vec![Some(1.001)], 0.1),
    ];
    let m = run(cfg(3, 1, false, false, EvidenceCfg::ml2()), &two);
    let slot = m.evidence.as_ref().unwrap().slots[0].as_ref().unwrap();
    let n = kish(&two, 0);
    let gamma = m.ready.edf[0];
    assert!(n - gamma < 0.0 && gamma > 0.0, "{n} {gamma}");
    assert!(slot.alpha.is_nan(), "{}", slot.alpha);
    let ev = EvidenceCfg {
        alpha_1: 0.5,
        ..EvidenceCfg::ml2()
    };
    let m = run(cfg(3, 1, true, false, ev), &rows(1, 1, 21));
    let slot = m.evidence.as_ref().unwrap().slots[0].as_ref().unwrap();
    assert!(slot.alpha.is_finite() && slot.alpha > 0.0, "{}", slot.alpha);
}

/// A flat target over one row leaves no noise precision to take at all
/// (`(n − c) / yᵀy` is `0 / 0`): the slot is not solved.
#[test]
fn one_row_with_no_feature_left_is_not_solved() {
    let m = run(cfg(3, 1, true, true, EvidenceCfg::ml2()), &rows(1, 1, 23));
    assert!(m.evidence.as_ref().unwrap().slots[0].is_none());
    assert!(
        m.coefficients()
            .is_none_or(|b| b[0].iter().all(|b| b.is_nan()))
    );
}

/// A posterior precision `α e + λ` of 0 can come of underflow alone: a
/// feature of spread 1e-82 beside a target of spread 1e81, unstandardized.
/// The fit is still taken, and the data's share of the slope reads 0.
#[test]
fn a_precision_that_underflows_to_zero_still_solves() {
    let rows: Vec<Row> = (0..100)
        .map(|i| {
            let s = if (i / 2) % 2 == 0 { 1.0 } else { -1.0 };
            let t = if i % 2 == 0 { 1.0 } else { -1.0 };
            let y = 1e81 * (0.3 * s + 0.91f64.sqrt() * t);
            (vec![1e-82 * s], vec![Some(y)], 1.0)
        })
        .collect();
    let ev = EvidenceCfg::ml2();
    let m = run(cfg(1, 1, true, false, ev), &rows);
    let got = evidence::solve_evidence_combo(
        &m.acc.grams.grams[0],
        &m.acc.cross,
        Some(&m.acc.tm),
        &m.acc.wj,
        &[0],
        &[0, 1],
        true,
        false,
        false,
        ev,
        2,
    );
    let fit = got[0].as_ref().expect("a fit");
    assert_eq!(fit.support[1], 0.0, "{:?}", fit.support);
    assert!(fit.beta[1].is_finite(), "{:?}", fit.beta);
}
