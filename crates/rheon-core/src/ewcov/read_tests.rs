//! Every statistic `ew_cov` reads against its definition over the rows: the
//! weighted moments, the shrunk matrix, the precision under the prior, the
//! distance and the log density, at widths on both sides of the correlation
//! lanes, in both of its bias forms and on both of its read paths.

use super::*;
use crate::{Decay, OnlineModel, Shrinkage, oracle};

/// Rows of `k` features with weights in `[0.5, 2.5)`, from a seed.
fn rows(k: usize, n: usize) -> Vec<(Vec<f64>, f64)> {
    let mut s = 11u64 + k as u64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let shared = next();
            let x = (0..k)
                .map(|i| 4.0 * next() - 2.0 + (i % 3) as f64 * shared)
                .collect();
            (x, 0.5 + 2.0 * next())
        })
        .collect()
}

struct Moments {
    w: f64,
    q: f64,
    first: f64,
    m: Vec<f64>,
    c: Vec<f64>,
}

fn moments(k: usize, seen: &[(Vec<f64>, f64)]) -> Moments {
    let w: f64 = seen.iter().map(|r| r.1).sum();
    let q: f64 = seen.iter().map(|r| r.1 * r.1).sum();
    let m: Vec<f64> = (0..k)
        .map(|i| seen.iter().map(|(x, w)| w * x[i]).sum::<f64>() / w)
        .collect();
    let c = (0..k * k)
        .map(|ij| {
            let (i, j) = (ij / k, ij % k);
            seen.iter()
                .map(|(x, w)| w * (x[i] - m[i]) * (x[j] - m[j]))
                .sum::<f64>()
                / w
        })
        .collect();
    Moments {
        w,
        q,
        first: seen[0].1,
        m,
        c,
    }
}

/// The values of `stats` in order, from the moments of the rows before `x`.
fn defined(
    k: usize,
    stats: &[EwCovStat],
    seen: &Moments,
    x: &[f64],
    shrink: Option<(f64, bool)>,
    bias: bool,
    prior: f64,
) -> Vec<f64> {
    let c = &seen.c;
    let shrunk: Vec<f64> = (0..k * k)
        .map(|ij| {
            let (i, j) = (ij / k, ij % k);
            match shrink {
                None => c[ij],
                Some((s, true)) => {
                    if i == j {
                        c[ij]
                    } else {
                        (1.0 - s) * c[ij]
                    }
                }
                Some((s, false)) => {
                    let mu = (0..k).map(|d| c[d * k + d]).sum::<f64>() / k as f64;
                    (1.0 - s) * c[ij] + if i == j { s * mu } else { 0.0 }
                }
            }
        })
        .collect();
    let at = |i: usize, j: usize| shrunk[i * k + j];
    let factor = if bias {
        1.0
    } else {
        seen.w * seen.w / (seen.w * seen.w - seen.q)
    };
    let ridge = prior * seen.first / seen.w;
    let ridged: Vec<f64> = (0..k * k)
        .map(|ij| shrunk[ij] + if ij % (k + 1) == 0 { ridge } else { 0.0 })
        .collect();
    let delta: Vec<f64> = (0..k).map(|i| x[i] - seen.m[i]).collect();
    let corr = |i: usize, j: usize| (at(i, j) / (at(i, i) * at(j, j)).sqrt()).clamp(-1.0, 1.0);
    let pairs = || (0..k).flat_map(move |i| (i + 1..k).map(move |j| (i, j)));
    let mut out = Vec::new();
    for stat in stats {
        match stat {
            EwCovStat::Mean => out.extend(&seen.m),
            EwCovStat::Var => out.extend((0..k).map(|i| factor * at(i, i))),
            EwCovStat::Std => out.extend((0..k).map(|i| (factor * at(i, i)).sqrt())),
            EwCovStat::Cov => out.extend(pairs().map(|(i, j)| factor * at(i, j))),
            EwCovStat::Corr => out.extend(pairs().map(|(i, j)| corr(i, j))),
            EwCovStat::RawCov => out.extend(
                (0..k)
                    .flat_map(|i| (i..k).map(move |j| (i, j)))
                    .map(|(i, j)| c[i * k + j] + seen.m[i] * seen.m[j]),
            ),
            EwCovStat::Shrinkage => out.push(shrink.map_or(0.0, |s| s.0)),
            EwCovStat::Mahal => {
                let y = oracle::solve(&ridged, &delta);
                let d2: f64 = y.iter().zip(&delta).map(|(a, b)| a * b).sum();
                out.push((d2 / factor).sqrt());
            }
            EwCovStat::Loglik => {
                let scaled: Vec<f64> = ridged.iter().map(|v| factor * v).collect();
                out.push(oracle::gaussian_log_density(&scaled, &delta));
            }
            EwCovStat::PartialCorr => {
                let p = oracle::inverse(&ridged);
                out.extend(
                    pairs().map(|(i, j)| -p[i * k + j] / (p[i * k + i] * p[j * k + j]).sqrt()),
                );
            }
            EwCovStat::LagCorr => unreachable!(),
        }
    }
    out
}

fn check(k: usize, stats: &[EwCovStat], shrinkage: Option<Shrinkage>, bias: bool) {
    let prior = 0.25;
    let needs_prior = stats.iter().any(|s| {
        matches!(
            s,
            EwCovStat::Mahal | EwCovStat::Loglik | EwCovStat::PartialCorr
        )
    });
    let cfg = EwCovCfg {
        bias,
        n_features: k,
        decay: Decay::Halflife(f64::INFINITY),
        stats: stats.to_vec(),
        min_weight: 0.0,
        precision_prior: needs_prior.then_some(prior),
        mahal_quantiles: Vec::new(),
        pca: 0,
        pca_every: 0.0,
        max_rows_between_pca: u32::MAX,
        lags: Vec::new(),
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: shrinkage.clone(),
    };
    let mut model = EwCovModel::new(cfg).unwrap();
    let rows = rows(k, 40);
    let (last, seen) = rows.split_last().unwrap();
    for (x, w) in seen {
        model.step(x, &[], 1.0, *w);
    }
    let got = model.step(&last.0, &[], 1.0, last.1).pred;
    let shrink = shrinkage.map(|s| {
        let diagonal = s.is_diagonal();
        match s {
            Shrinkage::Fixed { intensity, .. } | Shrinkage::FixedDiag { intensity } => {
                (intensity, diagonal)
            }
            _ => unreachable!(),
        }
    });
    let want = defined(k, stats, &moments(k, seen), &last.0, shrink, bias, prior);
    assert_eq!(got.len(), want.len(), "{k} {stats:?}");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-9 * w.abs().max(1.0),
            "k {k} {stats:?} {shrink:?} bias {bias} slot {i}: {g} {w}"
        );
    }
}

/// The elementwise statistics, by every order that fills the correlations'
/// deviations, with no shrinkage and toward the diagonal (read inline) and
/// the identity (read from a shrunk copy).
#[test]
fn the_elementwise_statistics_are_their_definitions() {
    use EwCovStat::{Corr, Cov, Mean, RawCov, Shrinkage as Intensity, Std, Var};
    let shrinks = [
        None,
        Some(Shrinkage::FixedDiag { intensity: 0.3 }),
        Some(Shrinkage::Fixed {
            intensity: 0.3,
            target: None,
        }),
    ];
    for k in [3, 10] {
        for bias in [true, false] {
            for shrinkage in &shrinks {
                let mut stats = vec![Mean, Var, Std, Corr, Cov, RawCov];
                if shrinkage.is_some() {
                    stats.push(Intensity);
                }
                check(k, &stats, shrinkage.clone(), bias);
                stats.swap(2, 3);
                check(k, &stats, shrinkage.clone(), bias);
            }
        }
    }
}

/// The distance, the density and the partial correlations, alone and
/// together, with and without shrinkage.
#[test]
fn the_precision_statistics_are_their_definitions() {
    use EwCovStat::{Corr, Cov, Loglik, Mahal, Mean, PartialCorr, RawCov, Std, Var};
    let shrinks = [None, Some(Shrinkage::FixedDiag { intensity: 0.3 })];
    for k in [3, 10] {
        for bias in [true, false] {
            for shrinkage in &shrinks {
                for stats in [
                    vec![Mahal],
                    vec![Loglik],
                    vec![PartialCorr],
                    vec![
                        Mean,
                        Var,
                        Std,
                        Cov,
                        Corr,
                        RawCov,
                        Mahal,
                        Loglik,
                        PartialCorr,
                    ],
                    vec![Mahal, Loglik],
                ] {
                    check(k, &stats, shrinkage.clone(), bias);
                }
            }
        }
    }
}
