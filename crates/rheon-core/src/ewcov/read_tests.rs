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
                    vec![Corr, Mahal],
                    vec![Corr, Loglik],
                ] {
                    check(k, &stats, shrinkage.clone(), bias);
                }
            }
        }
    }
}

fn cfg(stats: Vec<EwCovStat>, shrinkage: Option<Shrinkage>) -> EwCovCfg {
    EwCovCfg {
        bias: true,
        n_features: 2,
        decay: Decay::Halflife(f64::INFINITY),
        stats,
        min_weight: 0.0,
        precision_prior: Some(0.5),
        mahal_quantiles: Vec::new(),
        pca: 0,
        pca_every: 0.0,
        max_rows_between_pca: u32::MAX,
        lags: Vec::new(),
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage,
    }
}

fn reads_inline(cfg: EwCovCfg) -> u64 {
    let mut m = EwCovModel::new(cfg).unwrap();
    let before = INLINE_SHRUNK_READS.with(std::cell::Cell::get);
    for (x, w) in rows(2, 6) {
        m.step(&x, &[], 1.0, w);
    }
    INLINE_SHRUNK_READS.with(std::cell::Cell::get) - before
}

/// A diagonal shrinkage read of elementwise statistics alone is taken
/// without a copy of the moments; a distance, a quantile of it, a component
/// or the other target reads a shrunk copy.
#[test]
fn a_diagonal_shrinkage_of_elementwise_statistics_is_read_inline() {
    use EwCovStat::{Mahal, Mean, PartialCorr, Std};
    let diagonal = || Some(Shrinkage::FixedDiag { intensity: 0.5 });
    assert!(reads_inline(cfg(vec![Mean, Std], diagonal())) > 0);
    assert_eq!(reads_inline(cfg(vec![Mahal], diagonal())), 0);
    assert_eq!(reads_inline(cfg(vec![PartialCorr], diagonal())), 0);
    let mut with_quantiles = cfg(vec![Mahal], diagonal());
    with_quantiles.mahal_quantiles = vec![0.5];
    assert_eq!(reads_inline(with_quantiles), 0);
    let mut with_components = cfg(vec![Mean], diagonal());
    with_components.pca = 1;
    assert_eq!(reads_inline(with_components), 0);
    let identity = Some(Shrinkage::Fixed {
        intensity: 0.5,
        target: None,
    });
    assert_eq!(reads_inline(cfg(vec![Mean], identity)), 0);
    assert_eq!(reads_inline(cfg(vec![Mean], None)), 0);
}

/// A windowed model reads its `min_weight` floor by the Kish size of the
/// rows inside the window, `(Σw)² / Σw²`, or by their weight, and reports
/// that size to the stream only where the floor reads it.
#[test]
fn the_window_s_kish_size_is_its_rows() {
    let mut c = cfg(vec![EwCovStat::Mean], None);
    c.window = Some(3.0);
    c.min_weight = 1.7;
    let mut m = EwCovModel::new(c).unwrap();
    let weights = [1.0, 1.0, 10.0, 1.0, 1.0, 1.0, 1.0];
    let mut held: Vec<(f64, f64)> = Vec::new();
    for (t, &w) in weights.iter().enumerate() {
        let now = t as f64;
        // The rows stamped after `now − 3`, all before this one.
        let inside: Vec<f64> = held
            .iter()
            .filter(|(s, _)| *s > now - 3.0)
            .map(|r| r.1)
            .collect();
        let (sum, q) = (
            inside.iter().sum::<f64>(),
            inside.iter().map(|w| w * w).sum::<f64>(),
        );
        let kish = if q > 0.0 { sum * sum / q } else { 0.0 };
        m.stamp_next(crate::Stamp::from(now));
        let mut out = vec![9.0];
        m.set_min_weight_kish(true);
        assert!(m.min_weight_kish());
        assert!(m.target_kish_into(&mut out));
        assert_eq!(out.len(), 1);
        assert!((out[0] - kish).abs() < 1e-12, "{t}: {} {kish}", out[0]);
        assert!(!m.window_emptied());
        let read = m
            .clone()
            .step(&[0.0, 0.0], &[], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        assert_eq!(read.pred[0].is_finite(), kish >= 1.7, "{t}: {kish}");
        m.set_min_weight_kish(false);
        assert!(!m.min_weight_kish());
        assert!(!m.target_kish_into(&mut out));
        assert!(out.is_empty());
        let read = m
            .clone()
            .step(&[0.0, 0.0], &[], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        assert_eq!(read.pred[0].is_finite(), sum >= 1.7, "{t}: {sum}");
        m.set_min_weight_kish(true);
        m.step(&[w, 1.0], &[], if t == 0 { 0.0 } else { 1.0 }, w);
        held.push((now, w));
        assert!(m.window_bytes() > 1);
    }
    assert_eq!(
        EwCovModel::new(cfg(vec![], None)).unwrap().window_bytes(),
        0
    );
}

/// With the default floor and no window, a size the step already read is the
/// one the floor uses; under a window, or with the weight floor, it is read
/// afresh.
#[test]
fn a_reported_size_is_used_without_a_window_alone() {
    let mut c = cfg(vec![EwCovStat::Mean], None);
    c.min_weight = 1.9;
    let mut plain = EwCovModel::new(c.clone()).unwrap();
    plain.step(&[1.0, 2.0], &[], 1.0, 1.0);
    plain.set_min_weight_kish(true);
    assert!(plain.floor_met_reported(0.0, Some(100.0)));
    assert!(!plain.floor_met_reported(100.0, Some(0.0)));
    assert!(!plain.floor_met_reported(100.0, None));
    plain.set_min_weight_kish(false);
    assert!(plain.floor_met_reported(100.0, Some(0.0)));
    assert!(!plain.floor_met_reported(0.0, Some(100.0)));
    c.window = Some(3.0);
    let mut windowed = EwCovModel::new(c).unwrap();
    windowed.set_min_weight_kish(true);
    windowed.stamp_next(crate::Stamp::from(0.0));
    windowed.step(&[1.0, 2.0], &[], 0.0, 1.0);
    assert!(!windowed.floor_met_reported(100.0, Some(100.0)));
}

/// Diagonal shrinkage moves no lagged correlation: the inline read and the
/// read with a precision give the plain model's, whatever fills the standard
/// deviations first, in both bias forms.
#[test]
fn lagged_correlations_are_unmoved_by_diagonal_shrinkage() {
    use EwCovStat::{Corr, LagCorr, Mahal, Std};
    for bias in [true, false] {
        for stats in [
            vec![LagCorr],
            vec![Std, LagCorr],
            vec![Corr, LagCorr],
            vec![Mahal, LagCorr],
        ] {
            let run = |shrinkage: Option<Shrinkage>| {
                let mut c = cfg(stats.clone(), shrinkage);
                c.bias = bias;
                c.lags = vec![1, 2];
                let mut m = EwCovModel::new(c).unwrap();
                rows(2, 12)
                    .iter()
                    .map(|(x, w)| m.step(x, &[], 1.0, *w).pred)
                    .collect::<Vec<_>>()
            };
            let plain = run(None);
            let shrunk = run(Some(Shrinkage::FixedDiag { intensity: 0.5 }));
            let lagged = |p: &[f64]| p[p.len() - 8..].to_vec();
            for (a, b) in plain.iter().zip(&shrunk).skip(4) {
                assert!(lagged(a).iter().all(|v| v.is_finite()), "{stats:?}");
                for (x, y) in lagged(a).iter().zip(lagged(b)) {
                    assert!((x - y).abs() < 1e-12, "{stats:?} {bias}: {x} {y}");
                }
            }
        }
    }
}

/// A row of weight 0 keeps the Kish size the shrinkage reads, even one a gap
/// takes the whole history from.
#[test]
fn a_weightless_row_keeps_the_shrinkage_s_size() {
    let mut c = cfg(vec![EwCovStat::Mean], Some(Shrinkage::LedoitWolfDiag));
    c.decay = Decay::Halflife(1.0);
    let mut m = EwCovModel::new(c).unwrap();
    for (x, w) in rows(2, 6) {
        m.step(&x, &[], 1.0, w);
    }
    let size = |m: &EwCovModel| m.shrink.as_ref().unwrap().kish;
    let before = size(&m).expect("a size after six rows");
    m.step(&[1.0, 2.0], &[], 5000.0, 0.0);
    assert_eq!(size(&m), Some(before));
}

/// A held settle reads the model as it stands, and settling without a step
/// cuts the window where the next read would.
#[test]
fn a_held_settle_reads_the_model_as_it_stands() {
    let mut c = cfg(vec![EwCovStat::Mean], None);
    c.window = Some(3.0);
    c.min_weight = 0.5;
    let mut m = EwCovModel::new(c).unwrap();
    for t in 0..4 {
        m.stamp_next(crate::Stamp::from(f64::from(t)));
        m.step(&[f64::from(t), 0.0], &[], 1.0, 1.0);
    }
    let far = crate::Stamp::from(100.0);
    let read = |m: &EwCovModel| m.clone().step(&[0.0, 0.0], &[], 100.0, 1.0).pred[0];
    assert!(read(&m).is_nan(), "a read past the window holds no row");
    let mut held = m.clone();
    held.hold_settle();
    assert!(read(&held).is_finite(), "held, the rows stay");
    let mut settled = m.clone();
    settled.settle(far);
    assert!(settled.window_emptied());
    assert!(!m.window_emptied());
}

/// A read solves the precision once, and only where the partial correlations
/// ask for it; a distance and density without them take one factorization,
/// and neither is taken twice.
#[test]
fn a_read_takes_one_solve_of_the_kind_it_needs() {
    use EwCovStat::{Loglik, Mahal, Mean, PartialCorr};
    for (stats, inverses, factors) in [
        (vec![Mean], 0, 0),
        (vec![Mahal], 0, 0),
        (vec![Loglik], 0, 1),
        (vec![Mahal, Loglik], 0, 1),
        (vec![PartialCorr], 1, 0),
        (vec![PartialCorr, Mahal, Loglik], 1, 0),
    ] {
        let mut m = EwCovModel::new(cfg(stats.clone(), None)).unwrap();
        for (x, w) in rows(2, 5) {
            m.step(&x, &[], 1.0, w);
        }
        let before = (
            PRECISION_INVERSES.with(std::cell::Cell::get),
            LOGLIK_FACTORS.with(std::cell::Cell::get),
        );
        m.step(&[1.0, 2.0], &[], 1.0, 1.0);
        let after = (
            PRECISION_INVERSES.with(std::cell::Cell::get),
            LOGLIK_FACTORS.with(std::cell::Cell::get),
        );
        assert_eq!(
            (after.0 - before.0, after.1 - before.1),
            (inverses, factors),
            "{stats:?}"
        );
    }
}

/// A model deserialized without `restore`, whose statistics mask was never
/// made, reads what the model it was saved from reads.
#[test]
fn a_model_deserialized_without_restore_reads_as_it_was() {
    use EwCovStat::{Loglik, Mahal, PartialCorr};
    for stats in [vec![Loglik], vec![PartialCorr, Loglik], vec![Mahal]] {
        let mut m = EwCovModel::new(cfg(stats.clone(), None)).unwrap();
        for (x, w) in rows(2, 8) {
            m.step(&x, &[], 1.0, w);
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut raw: EwCovModel = rmp_serde::from_slice(&bytes).unwrap();
        let want = m.step(&[1.0, -1.0], &[], 1.0, 1.0).pred;
        let got = raw.step(&[1.0, -1.0], &[], 1.0, 1.0).pred;
        assert!(want.iter().all(|v| v.is_finite()), "{stats:?}");
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g - w).abs() < 1e-9 * w.abs().max(1.0),
                "{stats:?}: {g} {w}"
            );
        }
    }
}

/// The working space of a density keeps its factor between reads of one
/// order, and drops it for another.
#[test]
fn a_density_s_factor_is_dropped_for_another_order_alone() {
    let step = |k: usize, m: &mut EwCovModel| {
        let x: Vec<f64> = (0..k).map(|i| i as f64).collect();
        let before = SPARE_DROPS.with(std::cell::Cell::get);
        m.step(&x, &[], 1.0, 1.0);
        SPARE_DROPS.with(std::cell::Cell::get) - before
    };
    let model = |k: usize| {
        let mut c = cfg(vec![EwCovStat::Loglik], None);
        c.n_features = k;
        let mut m = EwCovModel::new(c).unwrap();
        for (x, w) in rows(k, 6) {
            m.step(&x, &[], 1.0, w);
        }
        m
    };
    let (mut two, mut three) = (model(2), model(3));
    step(2, &mut two);
    assert_eq!(step(2, &mut two), 0);
    assert_eq!(step(3, &mut three), 1);
    assert_eq!(step(3, &mut three), 0);
    assert_eq!(step(2, &mut two), 1);
}

/// A windowed Kish size is that of the window's rows whatever left it: a
/// subtraction kept no digit of it past a row this heavy, nor of the weight
/// itself where the rows are lighter still, and read a count of rows, or 0.
/// Where the squares are below the doubles, it is the count of rows.
#[test]
fn a_window_s_kish_size_outlives_a_heavy_row() {
    for (light, want) in [(1.0, 2.0), (1e-10, 2.0), (1e-170, 2.0)] {
        let mut c = cfg(vec![EwCovStat::Mean], None);
        c.window = Some(3.0);
        c.decay = Decay::Halflife(1e9);
        let mut m = EwCovModel::new(c).unwrap();
        // A heavy row, then light ones; read once the heavy one has left and
        // the window holds two of them.
        let mut out = Vec::new();
        m.set_min_weight_kish(true);
        for t in 0..8 {
            m.stamp_next(crate::Stamp::from(f64::from(t)));
            if t == 4 {
                assert!(m.target_kish_into(&mut out));
                break;
            }
            let w = if t == 0 { 1e10 } else { light };
            m.step(&[f64::from(t), 0.0], &[], 1.0, w);
        }
        assert!((out[0] - want).abs() < 1e-14, "{light}: {out:?}");
    }
}

/// The correlations of nine features or more are read on the lanes, by the
/// plain read and the inline shrunk one.
#[test]
fn wide_correlations_are_read_on_the_lanes() {
    for (k, taken) in [(8, 0), (9, 1), (12, 1)] {
        for shrinkage in [None, Some(Shrinkage::FixedDiag { intensity: 0.4 })] {
            let mut c = cfg(vec![EwCovStat::Corr], shrinkage);
            c.n_features = k;
            let mut m = EwCovModel::new(c).unwrap();
            for (x, w) in rows(k, 14) {
                m.step(&x, &[], 1.0, w);
            }
            let x = vec![0.5; k];
            let before = lower::CORR_LANES.with(std::cell::Cell::get);
            m.step(&x, &[], 1.0, 1.0);
            let after = lower::CORR_LANES.with(std::cell::Cell::get);
            assert_eq!(after - before, taken, "k {k}");
        }
    }
}

/// A component's share of a total variance of 0 is none, also where the
/// co-moments are not all zero: two equal features that jitter in their last
/// bits have variances read as 0 and a co-moment that is not.
#[test]
fn a_share_of_a_zero_total_is_none() {
    let mut c = cfg(vec![], None);
    c.pca = 1;
    c.max_rows_between_pca = 1;
    let mut m = EwCovModel::new(c).unwrap();
    for i in 0..12 {
        let v = 1.0 + f64::EPSILON * f64::from(i % 3);
        let out = m.step(&[v, v], &[], 1.0, 1.0);
        if i >= 2 {
            let (var, share) = (out.pred[0], out.pred[1]);
            assert!(var > 0.0 && var < 1e-30, "{i}: {var}");
            assert!(share.is_nan(), "{i}: {share}");
        }
    }
}

/// A row that comes late with a clock step of its own is taken out of the
/// window whole: the snapshots it is added to hold it at their own decay.
#[test]
fn a_late_row_with_its_own_step_leaves_no_residue() {
    let mut c = cfg(vec![EwCovStat::Mean], None);
    c.window = Some(3.0);
    c.decay = Decay::Halflife(1.0);
    let mut m = EwCovModel::new(c).unwrap();
    let feed = |m: &mut EwCovModel, stamp: f64, x: f64, d: f64| {
        m.stamp_next(crate::Stamp::from(stamp));
        m.step(&[x, 0.0], &[], d, 1.0).pred[0]
    };
    for t in 1..=6 {
        let d = if t == 1 { 0.0 } else { 1.0 };
        feed(&mut m, f64::from(t), f64::from(t), d);
    }
    feed(&mut m, 4.5, 100.0, 1.0);
    feed(&mut m, 7.0, 7.0, 1.0);
    // Read at 8: the rows stamped after 5, two clock steps apart.
    let got = feed(&mut m, 8.0, 8.0, 1.0);
    let want = (0.25 * 6.0 + 7.0) / 1.25;
    assert!((got - want).abs() < 1e-9, "{got} {want}");
}

/// Restored `EwCovModel` caches the Cholesky factor of `C + prior·scale·I`
/// across immutable `predict`, `mahal`, and `loglik` reads, stays bit-identical
/// to in-memory reads, and invalidates cleanly on `step` and window trims.
#[test]
fn load_predict_mahal_loglik_caches_factor_and_clears_on_update_and_trim() {
    let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    let factors = || MAHAL_CACHE_FACTORS.with(std::cell::Cell::get);
    let data = rows(5, 60);
    let probe = &data[55].0;

    // The last without `bias`, where what the moments are scaled by is not 1.
    for (label, stats, shrinkage, window, bias) in [
        ("mahal", vec![EwCovStat::Mahal], None, None, true),
        (
            "mahal_loglik_lw",
            vec![EwCovStat::Mahal, EwCovStat::Loglik],
            Some(Shrinkage::LedoitWolfDiag),
            None,
            true,
        ),
        (
            "windowed",
            vec![EwCovStat::Mahal, EwCovStat::Loglik],
            None,
            Some(20.0),
            true,
        ),
        (
            "unbiased",
            vec![EwCovStat::Mahal, EwCovStat::Loglik],
            None,
            None,
            false,
        ),
    ] {
        let mut c = cfg(stats, shrinkage);
        c.bias = bias;
        c.n_features = 5;
        c.decay = Decay::Halflife(30.0);
        c.window = window;
        let mut m = EwCovModel::new(c).unwrap();
        for (i, (x, w)) in data[..50].iter().enumerate() {
            if window.is_some() {
                m.stamp_next(crate::Stamp::from((i + 1) as f64));
            }
            m.step(x, &[], if i == 0 { 0.0 } else { 1.0 }, *w);
        }

        // In-memory baseline from an uncached step clone (`step` passes `use_cache = false`).
        let mut uncached = crate::Step::default();
        m.clone().step_row_into(probe, &[], 1.0, 0.0, &mut uncached);
        let want_mahal = m.mahal(probe);
        let want_ll = m.loglik(probe);

        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let mut restored = EwCovModel::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert!(!restored.mahal_factor.is_populated(), "{label}");
        let n0 = factors();
        let first = restored.predict(probe, 1.0);
        assert_eq!(factors(), n0 + 1, "{label}: first predict populates cache");
        assert!(restored.mahal_factor.is_populated(), "{label}");
        assert_eq!(bits(&first.pred), bits(&uncached.pred), "{label}");

        for _ in 0..4 {
            let again = restored.predict(probe, 1.0);
            assert_eq!(factors(), n0 + 1, "{label}: cached predict reused");
            assert_eq!(bits(&again.pred), bits(&uncached.pred), "{label}");
        }
        assert_eq!(
            restored.mahal(probe).to_bits(),
            want_mahal.to_bits(),
            "{label}"
        );
        assert_eq!(
            restored.loglik(probe).to_bits(),
            want_ll.to_bits(),
            "{label}"
        );
        assert_eq!(
            factors(),
            n0 + 1,
            "{label}: mahal/loglik reuse cached factor"
        );

        // Mutating `step` clears `mahal_factor` so subsequent reads reflect new state.
        if window.is_some() {
            m.stamp_next(crate::Stamp::from(51.0));
            restored.stamp_next(crate::Stamp::from(51.0));
        }
        m.step(&data[51].0, &[], 1.0, data[51].1);
        restored.step(&data[51].0, &[], 1.0, data[51].1);
        assert!(
            !restored.mahal_factor.is_populated(),
            "{label}: cleared on step"
        );
        let n1 = factors();
        let after = restored.predict(probe, 1.0);
        assert_eq!(factors(), n1 + 1, "{label}: recomputes after step");
        let want_after = m.predict(probe, 1.0);
        assert_eq!(bits(&after.pred), bits(&want_after.pred), "{label}");

        // Window trim via `settle` invalidates `mahal_factor` when the window moves.
        if window.is_some() {
            assert!(restored.mahal_factor.is_populated(), "{label}");
            let mut m_trimmed = m.clone();
            m_trimmed.settle(crate::Stamp::from(60.0));
            restored.settle(crate::Stamp::from(60.0));
            assert!(
                !restored.mahal_factor.is_populated(),
                "{label}: cleared on window trim"
            );
            let n2 = factors();
            let trimmed = restored.predict(probe, 1.0);
            assert_eq!(factors(), n2 + 1, "{label}: recomputes after trim");
            let want_trimmed = m_trimmed.predict(probe, 1.0);
            assert_eq!(bits(&trimmed.pred), bits(&want_trimmed.pred), "{label}");
        }
    }
}

/// Thinning a window's snapshot ring via `set_window_budget` can drop the
/// oldest boundary snapshot (`ring[0]`), moving the active window's covariance:
/// `mahal_factor` must clear so subsequent `predict()` matches a fresh clone
/// to the bit rather than reusing the pre-thinning factor.
#[test]
fn set_window_budget_thin_clears_mahal_factor() {
    let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    let data = rows(5, 30);
    let probe = &data[25].0;
    let mut c = cfg(vec![EwCovStat::Mahal, EwCovStat::Loglik], None);
    c.n_features = 5;
    c.decay = Decay::Halflife(30.0);
    c.window = Some(20.0);
    c.window_every = Some(1.0);
    let mut m = EwCovModel::new(c).unwrap();
    // Feed 24 rows so the snapshot ring holds an even number of snapshots
    // (making `keep_alternate` drop `ring[0]` and move the active boundary).
    for (i, (x, w)) in data[..24].iter().enumerate() {
        m.stamp_next(crate::Stamp::from((i + 1) as f64));
        m.step(x, &[], if i == 0 { 0.0 } else { 1.0 }, *w);
    }
    let before = m.predict(probe, 1.0);
    assert!(m.mahal_factor.is_populated());

    let mut fresh = m.clone();
    assert!(!fresh.mahal_factor.is_populated());
    let thin = Some(crate::WindowBudget::Thin(1e-6));
    m.set_window_budget(thin);
    fresh.set_window_budget(thin);
    assert!(
        !m.mahal_factor.is_populated(),
        "set_window_budget must clear mahal_factor"
    );

    let after = m.predict(probe, 1.0);
    let want = fresh.predict(probe, 1.0);
    assert_ne!(
        bits(&after.pred),
        bits(&before.pred),
        "thinning should move the active window boundary"
    );
    assert_eq!(
        bits(&after.pred),
        bits(&want.pred),
        "predict after thinning must match a fresh clone to the bit"
    );
}
