//! `corrchange`: the critical value's wiring, the refusal's remedy, and
//! what a `sequential` period recovers from its history (`rebuild`), each
//! against its definition written out here.

use super::*;
use crate::{OnlineModel, SplitMix64, Stamp};

/// One way a saved period can be changed.
type Change = Box<dyn Fn(&mut Monitoring)>;

fn cfg(d: usize, kind: CorrChangeKind) -> CorrChangeCfg {
    CorrChangeCfg {
        n_features: d,
        kind,
        span_rows: 200,
        alpha: 0.05,
        alpha_adjust: "bonferroni".into(),
        bandwidth: None,
        scalar: false,
        decay: Decay::Halflife(f64::INFINITY),
        crit: None,
        n_perm: 40,
        permute_every_rows: 25,
        perm_block: 1,
        norm: ChangeNorm::L1,
        seed: 3,
        reset: false,
        monitor_rows: 0,
        boundary_gamma: 0.0,
        permute_every: None,
        span_clock: None,
        monitor_clock: None,
        max_state_bytes: None,
        emit_n_flagged: false,
    }
}

fn normals(seed: u64) -> impl FnMut() -> f64 {
    let mut g = SplitMix64::new(seed);
    move || {
        let u = ((g.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let v = ((g.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// `m` rows of `d` columns with correlation about 0.4 between every two,
/// heavier-tailed than a normal so the influence series' kurtosis is far
/// from 1.
fn history(m: usize, d: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut z = normals(seed);
    (0..m)
        .map(|_| {
            let f = z();
            let s = if z() > 0.8 { 3.0 } else { 1.0 };
            (0..d).map(|_| s * (0.63 * f + 0.78 * z())).collect()
        })
        .collect()
}

#[test]
fn a_statistic_is_past_its_critical_value_only_above_it() {
    assert!(above(2.0, 1.0));
    assert!(!above(1.0, 1.0), "at the critical value is not past it");
    assert!(!above(0.5, 1.0));
    assert!(!above(f64::NAN, 1.0) && !above(1.0, f64::NAN));
}

#[test]
fn a_remedys_bound_is_rounded_up_to_three_figures() {
    assert_eq!(up_to_three(2.3451e-10), "2.35e-10");
    assert_eq!(up_to_three(1.5e-10), "1.50e-10");
    assert_eq!(up_to_three(0.000_012_301), "1.24e-5");
    assert_eq!(up_to_three(7.0), "7.00e0");
    // The figure falls short of the value by no more than its rounding
    // guard, 1e-11 of it, and passes it by under 1%.
    for x in [1.0 / 3.0, 4.7619e-7, 9.999_999e-9] {
        let got: f64 = up_to_three(x).parse().unwrap();
        assert!(got >= x * (1.0 - 1e-11) && got <= x * 1.01, "{x}: {got}");
    }
}

#[test]
fn permute_every_of_zero_is_every_report_and_below_it_is_refused() {
    let with = |p: f64| CorrChangeCfg {
        permute_every: Some(p),
        ..cfg(2, CorrChangeKind::Window)
    };
    assert_eq!(with(0.0).validate(), Ok(()));
    assert_eq!(with(f64::INFINITY).validate(), Ok(()));
    for bad in [-1.0, f64::NAN] {
        let e = with(bad).validate().unwrap_err();
        assert!(e.contains("permute_every must be at least 0"), "{bad}: {e}");
    }
}

/// `P(sup_{[0,1]} |W| ≤ c)`, the classical series: for the straight boundary
/// (`γ = 0`) the crossing probability of `|V(b)|/(1 + b)` over all `b`
/// is that of `|W|` over `[0, 1]` (Doob's transform), so the critical value
/// solves it at `1 − alpha`.
fn sup_abs_w_cdf(c: f64) -> f64 {
    use std::f64::consts::PI;
    let mut sum = 0.0;
    for k in 0..60 {
        let n = f64::from(2 * k + 1);
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign / n * (-PI * PI * n * n / (8.0 * c * c)).exp();
    }
    4.0 / PI * sum
}

#[test]
fn a_clock_sequential_critical_value_is_the_boundarys_quantile_alone() {
    for (d, alpha) in [(2usize, 0.05), (3, 0.05), (3, 0.01)] {
        let c = CorrChangeCfg {
            span_rows: 0,
            span_clock: Some(30.0),
            monitor_clock: Some(60.0),
            alpha,
            ..cfg(d, CorrChangeKind::Sequential)
        };
        let pairs = (d * (d - 1) / 2) as f64;
        let crit = c.fixed_crit().expect("sequential has one");
        assert!(
            (sup_abs_w_cdf(crit) - (1.0 - alpha / pairs)).abs() < 1e-9,
            "d={d} alpha={alpha}: {crit}"
        );
    }
    // A configured value stands.
    let c = CorrChangeCfg {
        span_rows: 0,
        span_clock: Some(30.0),
        crit: Some(2.5),
        ..cfg(2, CorrChangeKind::Sequential)
    };
    assert_eq!(c.fixed_crit(), Some(2.5));
}

#[test]
fn monitors_default_bandwidth_is_the_log_of_the_span() {
    // ⌊ln 200⌋ = 5 and ⌊ln 60⌋ = 4.
    for (t, want) in [(200usize, 5usize), (60, 4)] {
        let auto = cfg(2, CorrChangeKind::Monitor);
        let set = |b: usize| CorrChangeCfg {
            bandwidth: Some(b),
            ..auto.clone()
        };
        assert_eq!(
            auto.monitor_crit(t).to_bits(),
            set(want).monitor_crit(t).to_bits(),
            "T = {t}"
        );
        assert_ne!(
            auto.monitor_crit(t).to_bits(),
            set(1).monitor_crit(t).to_bits(),
            "T = {t}"
        );
    }
}

/// The history's pair of columns 0 and 1 by the definitions: the
/// correlation, and the influence series `x̃ỹ − (ρ̂/2)(x̃² + ỹ²)` of the rows
/// standardised at their own means and population deviations.
fn pair_influence(rows: &[Vec<f64>]) -> (f64, Vec<f64>) {
    let m = rows.len() as f64;
    let col = |c: usize| {
        let mean = rows.iter().map(|r| r[c]).sum::<f64>() / m;
        let sd = (rows.iter().map(|r| (r[c] - mean).powi(2)).sum::<f64>() / m).sqrt();
        rows.iter().map(|r| (r[c] - mean) / sd).collect::<Vec<_>>()
    };
    let (x, y) = (col(0), col(1));
    let rho = x.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>() / m;
    let xi = x
        .iter()
        .zip(&y)
        .map(|(a, b)| a * b - rho / 2.0 * (a * a + b * b))
        .collect();
    (rho, xi)
}

/// The Bartlett long-run variance of a zero-sum series at bandwidth `gamma`.
fn lrv(s: &[f64], gamma: usize) -> f64 {
    let t = s.len() as f64;
    let acf = |l: usize| (l..s.len()).map(|i| s[i] * s[i - l]).sum::<f64>() / t;
    (1..gamma).fold(acf(0), |v, l| {
        v + 2.0 * (1.0 - l as f64 / gamma as f64) * acf(l)
    })
}

/// `E[lrv] / E[lag-0 mean square]` of an exchangeable series that sums to 0.
fn zero_sum_factor(m: usize, gamma: usize) -> f64 {
    let mf = m as f64;
    let s: f64 = (1..gamma.min(m))
        .map(|l| (1.0 - l as f64 / gamma as f64) * (m - l) as f64)
        .sum();
    1.0 - 2.0 * s / (mf * (mf - 1.0))
}

fn lag_weights_sq(gamma: usize) -> f64 {
    (1..gamma)
        .map(|l| (1.0 - l as f64 / gamma as f64).powi(2))
        .sum()
}

fn kurtosis_less_one(s: &[f64]) -> f64 {
    let t = s.len() as f64;
    let m2 = s.iter().map(|v| v * v).sum::<f64>() / t;
    let m4 = s.iter().map(|v| v.powi(4)).sum::<f64>() / t;
    m4 / (m2 * m2) - 1.0
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b.abs().max(1e-300)
}

/// A `sequential` model of two columns and `m` rows of history, and the
/// period that history begins.
fn begun(m: usize, rows: &[Vec<f64>]) -> (CorrChange, Monitoring) {
    let c = CorrChangeCfg {
        span_rows: m,
        monitor_rows: 40,
        ..cfg(2, CorrChangeKind::Sequential)
    };
    let model = CorrChange::new(c).unwrap();
    let mon = model.begin_monitoring(rows);
    (model, mon)
}

/// What a period keeps of its history, against the definitions: the
/// degrees of freedom's kurtosis and the history's debiased lag-0 variance
/// and autocorrelation ratio on Fisher's scale.
#[test]
fn a_periods_scale_is_recovered_from_its_history_by_the_definitions() {
    for (m, seed) in [(40usize, 1u64), (100, 2), (250, 3)] {
        let rows = history(m, 2, seed);
        let (_, mon) = begun(m, &rows);
        let gamma = (m as f64).ln().floor() as usize;
        let (rho, xi) = pair_influence(&rows);
        let l0 = xi.iter().map(|v| v * v).sum::<f64>() / m as f64;
        let omr2 = 1.0 - rho * rho;
        let fb = (m as f64 - 1.0) / (m as f64 + 1.0);
        assert!(close(mon.lags_sq, lag_weights_sq(gamma)), "{}", mon.lags_sq);
        assert!(
            close(mon.kurt_m1[0], kurtosis_less_one(&xi)),
            "m={m}: {} vs {}",
            mon.kurt_m1[0],
            kurtosis_less_one(&xi)
        );
        assert!(close(mon.var0_h[0], l0 / (omr2 * omr2 * fb)), "m={m}");
        assert!(
            close(
                mon.ac_h[0],
                lrv(&xi, gamma) / (l0 * zero_sum_factor(m, gamma))
            ),
            "m={m}: {}",
            mon.ac_h[0]
        );
    }
}

/// The inflation a row reads is the sup law's at the pooled degrees of
/// freedom `2 / ((κ − 1)/(I_h + I_k) + 4 Σ w²/I_h)`.
#[test]
fn the_inflation_is_read_at_the_pooled_degrees_of_freedom() {
    let m = 100;
    let rows = history(m, 2, 7);
    let (model, mon) = begun(m, &rows);
    let gamma = (m as f64).ln().floor() as usize;
    let (_, xi) = pair_influence(&rows);
    let (km1, lags) = (kurtosis_less_one(&xi), lag_weights_sq(gamma));
    assert!(lags > 0.0 && km1 > 0.0);
    let alpha = model.cfg.pair_alpha();
    for (i_h, i_k) in [(97.0, 3.0), (97.0, 30.0), (20.0, 200.0)] {
        let nu = 2.0 / (km1 / (i_h + i_k) + 4.0 * lags / i_h);
        let want = crate::boundary::sup_inflation(nu, alpha);
        let got = mon.infl_for(0, i_h, i_k);
        assert!(
            want > 1.0 && close(got, want),
            "{i_h} {i_k}: {got} vs {want}"
        );
    }
    // No kurtosis excess and no lags: the scale is known, the plain value.
    let mut known = mon.clone();
    known.kurt_m1 = vec![0.0];
    known.lags_sq = 0.0;
    assert_eq!(known.infl_for(0, 97.0, 3.0), 1.0);
    // No estimate of the kurtosis: none.
    known.kurt_m1 = vec![f64::NAN];
    assert!(known.infl_for(0, 97.0, 3.0).is_nan());
    // A period begun before the degrees of freedom were kept.
    known.kurt_m1.clear();
    assert_eq!(known.infl_for(0, 97.0, 3.0), 1.0);
}

/// A history that leaves no scale on a pair, whether its state says so by a
/// NaN, a scale, lag-0 variance or degrees of freedom that are not above 0,
/// or a correlation at ±1, rebuilds to no verdict for it.
#[test]
fn a_history_with_no_scale_rebuilds_to_no_verdict() {
    let m = 60;
    let rows = history(m, 2, 11);
    let (model, good) = begun(m, &rows);
    let rebuilt = |f: &dyn Fn(&mut Monitoring)| {
        let mut mon = good.clone();
        f(&mut mon);
        mon.rebuild(&model.cfg);
        mon
    };
    assert!(good.var0_h[0].is_finite() && good.ac_h[0].is_finite());
    let none: [(&str, Change); 10] = [
        ("scale 0", Box::new(|m| m.scale[0] = 0.0)),
        ("scale below 0", Box::new(|m| m.scale[0] = -1.0)),
        ("scale inf", Box::new(|m| m.scale[0] = f64::INFINITY)),
        ("scale NaN", Box::new(|m| m.scale[0] = f64::NAN)),
        ("lag-0 0", Box::new(|m| m.lrv0[0] = 0.0)),
        ("lag-0 below 0", Box::new(|m| m.lrv0[0] = -1.0)),
        ("lag-0 inf", Box::new(|m| m.lrv0[0] = f64::INFINITY)),
        ("lag-0 NaN", Box::new(|m| m.lrv0[0] = f64::NAN)),
        ("collinear", Box::new(|m| m.level[0] = 1.0)),
        ("past collinear", Box::new(|m| m.level[0] = -1.0)),
    ];
    for (name, f) in &none {
        let mon = rebuilt(f);
        assert!(
            mon.var0_h[0].is_nan() && mon.ac_h[0].is_nan(),
            "{name}: {} {}",
            mon.var0_h[0],
            mon.ac_h[0]
        );
    }
    assert!(rebuilt(&|m| m.nu[0] = 0.0).kurt_m1[0].is_nan());
    assert!(rebuilt(&|m| m.nu[0] = f64::NAN).kurt_m1[0].is_nan());
}

/// A state saved before the lag-0 variance was kept reads the history's
/// scale with a unit autocorrelation ratio: `var0 = s² / (debias · c0)`.
#[test]
fn a_state_without_the_lag_0_variance_takes_a_unit_ratio() {
    let m = 80;
    let rows = history(m, 2, 13);
    let (model, mut mon) = begun(m, &rows);
    let s = mon.scale[0];
    let (rho, _) = pair_influence(&rows);
    mon.lrv0.clear();
    mon.rebuild(&model.cfg);
    let gamma = (m as f64).ln().floor() as usize;
    let omr2 = 1.0 - rho * rho;
    let fb = (m as f64 - 1.0) / (m as f64 + 1.0);
    let want = s * s / (omr2 * omr2 * fb * zero_sum_factor(m, gamma));
    assert!(close(mon.var0_h[0], want), "{} vs {want}", mon.var0_h[0]);
    assert_eq!(mon.ac_h[0], 1.0);
}

/// A `scalar` `sequential` model with `m` rows of history of `u`, and the
/// period that history begins.
fn begun_scalar(m: usize, us: &[f64]) -> (CorrChange, Monitoring) {
    let c = CorrChangeCfg {
        span_rows: m,
        monitor_rows: 40,
        scalar: true,
        ..cfg(3, CorrChangeKind::Sequential)
    };
    let model = CorrChange::new(c).unwrap();
    let rows: Vec<Vec<f64>> = us.iter().map(|&u| vec![u]).collect();
    let mon = model.begin_monitoring(&rows);
    (model, mon)
}

/// `m` values of `u`, correlated from one to the next and skewed.
fn scalar_history(m: usize, seed: u64) -> Vec<f64> {
    let mut z = normals(seed);
    let mut prev = 0.0;
    (0..m)
        .map(|_| {
            let e = z();
            prev = 0.5 * prev + e + 0.3 * e * e;
            prev
        })
        .collect()
}

/// `scalar`'s history keeps the lag-0 variance of `u` debiased by
/// `(m − 1)/m`, and the ratio of its long-run to its lag-0 variance over the
/// finite-sample factor of a series that sums to 0.
#[test]
fn a_scalar_periods_scale_is_recovered_by_the_definitions() {
    for (m, seed) in [(40usize, 4u64), (120, 5)] {
        let us = scalar_history(m, seed);
        let (model, mut mon) = begun_scalar(m, &us);
        let mean = us.iter().sum::<f64>() / m as f64;
        let v: Vec<f64> = us.iter().map(|u| u - mean).collect();
        let gamma = (m as f64).ln().floor() as usize;
        let l0 = v.iter().map(|x| x * x).sum::<f64>() / m as f64;
        let fb = (m as f64 - 1.0) / m as f64;
        assert!(close(mon.level[0], mean), "m={m}: {}", mon.level[0]);
        assert!(close(mon.var0_h[0], l0 / fb), "m={m}: {}", mon.var0_h[0]);
        let ratio = lrv(&v, gamma) / (l0 * zero_sum_factor(m, gamma));
        assert!(close(mon.ac_h[0], ratio), "m={m}: {}", mon.ac_h[0]);
        // Without the lag-0 variance: the scale alone, a unit ratio.
        let s = mon.scale[0];
        mon.lrv0.clear();
        mon.rebuild(&model.cfg);
        let want = s * s / (fb * zero_sum_factor(m, gamma));
        assert!(close(mon.var0_h[0], want), "m={m}: {}", mon.var0_h[0]);
        assert_eq!(mon.ac_h[0], 1.0);
    }
}

#[test]
fn a_scalar_history_with_no_scale_rebuilds_to_no_verdict() {
    let m = 60;
    let (model, good) = begun_scalar(m, &scalar_history(m, 17));
    assert!(good.var0_h[0].is_finite() && good.ac_h[0].is_finite());
    let rebuilt = |f: &dyn Fn(&mut Monitoring)| {
        let mut mon = good.clone();
        f(&mut mon);
        mon.rebuild(&model.cfg);
        mon
    };
    let none: [(&str, Change); 9] = [
        ("scale 0", Box::new(|m| m.scale[0] = 0.0)),
        ("scale below 0", Box::new(|m| m.scale[0] = -1.0)),
        ("scale inf", Box::new(|m| m.scale[0] = f64::INFINITY)),
        ("scale NaN", Box::new(|m| m.scale[0] = f64::NAN)),
        ("lag-0 0", Box::new(|m| m.lrv0[0] = 0.0)),
        ("lag-0 below 0", Box::new(|m| m.lrv0[0] = -1.0)),
        ("lag-0 inf", Box::new(|m| m.lrv0[0] = f64::INFINITY)),
        ("lag-0 NaN", Box::new(|m| m.lrv0[0] = f64::NAN)),
        ("one row of history", Box::new(|m| m.history = 1)),
    ];
    for (name, f) in &none {
        let mon = rebuilt(f);
        assert!(
            mon.var0_h[0].is_nan() && mon.ac_h[0].is_nan(),
            "{name}: {} {}",
            mon.var0_h[0],
            mon.ac_h[0]
        );
    }
}

/// The delta method's variance is 0 at `|ρ| = 1`, so a correlation whose
/// `1 − ρ²` is within 64 ε of 0 gives no scale.
#[test]
fn a_correlation_within_rounding_of_one_gives_no_scale() {
    let m = 60;
    let (model, mon) = begun(m, &history(m, 2, 19));
    let rebuilt = |level: f64| {
        let mut mon = mon.clone();
        mon.level[0] = level;
        mon.rebuild(&model.cfg);
        mon
    };
    // `1 − 2⁻⁴⁷` leaves `1 − ρ² = 64 ε` exactly.
    let at = 1.0 - 2f64.powi(-47);
    assert_eq!(1.0 - at * at, 64.0 * f64::EPSILON);
    assert!(rebuilt(at).var0_h[0].is_nan());
    assert!(rebuilt(-at).var0_h[0].is_nan());
    assert!(rebuilt(1.0 - 2f64.powi(-40)).var0_h[0].is_finite());
}

/// The row form's `window` holds two windows of rows: at ten columns, 80
/// bytes a row, 419,430 rows a window are under 64 MiB and one more over.
#[test]
fn a_row_windows_two_windows_are_both_counted_against_the_ceiling() {
    let at = |rows: usize| CorrChangeCfg {
        n_features: 10,
        span_rows: rows,
        ..cfg(10, CorrChangeKind::Window)
    };
    assert!(check_new(&at(419_430)).is_ok());
    let e = check_new(&at(419_431)).unwrap_err();
    assert!(e.contains("67108960 bytes"), "{e}");
}

/// A clock form's held bytes: 8 a number for each row held, the row's key
/// beside it under `window`, and a fixed part of the model and
/// `8 (d² + 4 d)` bytes.
#[test]
fn the_held_bytes_count_rows_keys_and_the_fixed_part() {
    let key = std::mem::size_of::<Stamp>() as u64;
    for d in [2usize, 3, 7] {
        for (kind, scalar, beside) in [
            (CorrChangeKind::Monitor, false, 0),
            (CorrChangeKind::Sequential, false, 0),
            (CorrChangeKind::Window, false, key),
            (CorrChangeKind::Monitor, true, 0),
        ] {
            let c = CorrChangeCfg {
                span_rows: 0,
                span_clock: Some(10.0),
                monitor_clock: (kind == CorrChangeKind::Sequential).then_some(10.0),
                scalar,
                ..cfg(d, kind)
            };
            let m = CorrChange::new(c).unwrap();
            let width = if scalar { 1 } else { d } as u64;
            let fixed = (std::mem::size_of::<CorrChange>() + 8 * (d * d + 4 * d)) as u64;
            assert_eq!(m.held_bytes_for(0), fixed, "{kind:?} d={d}");
            assert_eq!(
                m.held_bytes_for(5),
                fixed + 5 * (8 * width + beside),
                "{kind:?} d={d}"
            );
        }
    }
}

#[test]
fn a_flag_is_withheld_only_where_the_statistic_and_critical_value_are_numbers() {
    let n = f64::NAN;
    assert!(CorrChange::flag_withheld(&[1.0, 2.0, n]));
    assert!(CorrChange::flag_withheld(&[1.0, 2.0, n, 0.0, n]));
    for other in [
        &[n, 2.0, n][..],
        &[1.0, n, n],
        &[1.0, 2.0, 0.0],
        &[1.0, 2.0, 1.0],
        &[f64::INFINITY, 2.0, n],
        &[1.0, 2.0],
        &[],
    ] {
        assert!(!CorrChange::flag_withheld(other), "{other:?}");
    }
}

#[test]
fn a_cusum_without_a_positive_deviation_has_no_statistic() {
    let s = [1.0, -3.0, 2.0];
    for sd in [0.0, -1.0, f64::NAN] {
        let (stat, at) = CorrChange::cusum(&s, sd);
        assert!(stat.is_nan() && at == 0, "{sd}: {stat} {at}");
    }
    // The largest |partial sum| is 2, at the second row, over √3 · 4.
    let (stat, at) = CorrChange::cusum(&s, 4.0);
    assert!(close(stat, 2.0 / (3f64.sqrt() * 4.0)), "{stat}");
    assert_eq!(at, 2);
}

/// The quadrant CUSUM by its definition: the signs of each column about its
/// median (the middle value of an odd span, the middle two's mean of an even
/// one), their product, centred, summed against its Bartlett deviation.
fn quadrant_longhand(rows: &[Vec<f64>], gamma: usize) -> (f64, usize) {
    let t = rows.len();
    let signs = |c: usize| {
        let mut v: Vec<f64> = rows.iter().map(|r| r[c]).collect();
        v.sort_by(f64::total_cmp);
        let med = if t % 2 == 1 {
            v[(t - 1) / 2]
        } else {
            (v[t / 2 - 1] + v[t / 2]) / 2.0
        };
        rows.iter()
            .map(|r| {
                if r[c] == med {
                    0.0
                } else {
                    (r[c] - med).signum()
                }
            })
            .collect::<Vec<f64>>()
    };
    let (x, y) = (signs(0), signs(1));
    let s: Vec<f64> = x.iter().zip(&y).map(|(a, b)| a * b).collect();
    let mean = s.iter().sum::<f64>() / t as f64;
    let s: Vec<f64> = s.iter().map(|v| v - mean).collect();
    let mut run = 0.0;
    let (mut best, mut at) = (0.0, 0);
    for (i, v) in s.iter().enumerate() {
        run += v;
        if run.abs() > best {
            (best, at) = (run.abs(), i + 1);
        }
    }
    (best / ((t as f64).sqrt() * lrv(&s, gamma).sqrt()), at)
}

#[test]
fn the_quadrant_cusum_is_its_definition_for_odd_and_even_spans() {
    for t in [40usize, 41, 80, 81] {
        let rows = history(t, 2, 23);
        let model = CorrChange::new(cfg(2, CorrChangeKind::Monitor)).unwrap();
        let gamma = (t as f64).ln().floor() as usize;
        let want = quadrant_longhand(&rows, gamma);
        let got = model.quadrant_pair(&rows, 0, 1);
        assert!(close(got.0, want.0), "T={t}: {got:?} vs {want:?}");
        assert_eq!(got.1, want.1, "T={t}");
    }
}

/// A bandwidth of the span's rows has a long-run variance to read, one past
/// them none: for the quadrant CUSUM and `scalar`'s mean alike.
#[test]
fn a_bandwidth_past_the_spans_rows_has_no_statistic() {
    let t = 30;
    let at = |bandwidth: usize| {
        CorrChange::new(CorrChangeCfg {
            bandwidth: Some(bandwidth),
            ..cfg(2, CorrChangeKind::Monitor)
        })
        .unwrap()
    };
    let rows = history(t, 2, 29);
    assert!(at(t).quadrant_pair(&rows, 0, 1).0.is_finite());
    assert!(at(t + 1).quadrant_pair(&rows, 0, 1).0.is_nan());
    assert!(at(t).quadrant_pair::<Vec<f64>>(&[], 0, 1).0.is_nan());
    let us: Vec<Vec<f64>> = scalar_history(t, 31).into_iter().map(|u| vec![u]).collect();
    assert!(at(t).scalar_stat_at(&us).0.is_finite());
    assert!(at(t + 1).scalar_stat_at(&us).0.is_nan());
}

#[test]
fn the_lag_0_variance_is_the_mean_square_and_none_where_it_is_not_positive() {
    assert_eq!(CorrChange::lag0_var(&[3.0, -4.0]), 12.5);
    for none in [&[][..], &[0.0, 0.0], &[f64::INFINITY], &[f64::NAN, 1.0]] {
        assert!(CorrChange::lag0_var(none).is_nan(), "{none:?}");
    }
}

/// A pair past `crit` whose scale ratio moved is read from its quadrant
/// CUSUM, which flags only past `crit` too.
#[test]
fn a_moved_ratio_flags_only_where_the_quadrant_cusum_passes_crit() {
    let rows = history(60, 2, 37);
    let model = CorrChange::new(cfg(2, CorrChangeKind::Monitor)).unwrap();
    let (q, at) = model.quadrant_pair(&rows, 0, 1);
    assert!(q.is_finite() && q > 0.0);
    let p = PairStat {
        stat: q + 1.0,
        at: 7,
        ratio: q + 1.0,
    };
    let mut held = false;
    assert_eq!(model.pair_verdict(&rows, 0, 1, &p, q, &mut held), None);
    let below = q - q * 1e-12;
    assert_eq!(
        model.pair_verdict(&rows, 0, 1, &p, below, &mut held),
        Some((q, at))
    );
    assert!(!held);
}

/// A history whose own constancy test flags it is no baseline: `scalar`'s
/// is stable where `u` is level and not where it steps half way.
#[test]
fn a_scalar_history_that_steps_is_not_a_stable_baseline() {
    let m = 100;
    let (model, _) = begun_scalar(m, &scalar_history(m, 41));
    let level: Vec<Vec<f64>> = scalar_history(m, 41).into_iter().map(|u| vec![u]).collect();
    assert!(model.history_stable(&level));
    let stepped: Vec<Vec<f64>> = level
        .iter()
        .enumerate()
        .map(|(i, r)| vec![r[0] + if i < m / 2 { 0.0 } else { 100.0 }])
        .collect();
    assert!(!model.history_stable(&stepped));
}

/// Three columns, uncorrelated.
fn noise(n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut z = normals(seed);
    (0..n).map(|_| vec![z(), z(), z()]).collect()
}

fn clock_window(span: f64) -> CorrChangeCfg {
    CorrChangeCfg {
        span_rows: 0,
        span_clock: Some(span),
        ..cfg(3, CorrChangeKind::Window)
    }
}

/// A model's state as saved: `PartialEq` would compare the `NaN` critical
/// value of the kinds that have none.
fn saved(m: &CorrChange) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

/// Step `rows` on the row clock.
fn run(m: &mut CorrChange, rows: &[Vec<f64>]) {
    for (i, x) in rows.iter().enumerate() {
        m.stamp_next_on_rows(Stamp::from((i + 1) as f64));
        m.step(x, &[], 1.0, 1.0);
    }
}

/// A saved state restores to the model it came from, and one whose saved
/// values do not fit its own clock, counts or keys is refused.
#[test]
fn a_state_whose_clock_keys_or_counts_do_not_fit_is_refused() {
    use crate::ModelState;
    let mut window = CorrChange::new(clock_window(10.0)).unwrap();
    run(&mut window, &noise(30, 1));
    assert!(window.perm_crit.is_some() && window.perm_counts.is_some());
    let mut rows = CorrChange::new(CorrChangeCfg {
        span_rows: 10,
        ..cfg(3, CorrChangeKind::Window)
    })
    .unwrap();
    run(&mut rows, &noise(30, 1));
    assert!(rows.perm_crit.is_some());
    for good in [&window, &rows] {
        assert_eq!(
            saved(&CorrChange::restore(&good.state()).unwrap()),
            saved(good)
        );
    }
    let refused = |m: &CorrChange, f: &dyn Fn(&mut CorrChange), why: &str| {
        let mut s = m.state();
        let ModelState::CorrChange(inner) = &mut s.model else {
            unreachable!()
        };
        f(inner);
        assert!(CorrChange::restore(&s).is_err(), "{why}");
    };
    refused(
        &window,
        &|m| {
            m.keys.pop_back();
        },
        "a key short",
    );
    refused(&window, &|m| m.clock = None, "no clock");
    // Counts go with a draw taken, whether or not it yielded a value.
    refused(
        &window,
        &|m| {
            m.perm_drawn = false;
            m.perm_crit = None;
        },
        "counts without a draw",
    );
    let mut valueless = window.clone();
    valueless.perm_crit = None;
    let back = CorrChange::restore(&valueless.state()).unwrap();
    assert_eq!(saved(&back), saved(&valueless));
    refused(&rows, &|m| m.perm_counts = Some([10, 10]), "counts on rows");
    refused(
        &rows,
        &|m| m.clock = window.clock.clone(),
        "a clock on rows",
    );
    refused(
        &rows,
        &|m| m.since_draw = Some(Since::default()),
        "a draw clock",
    );
}

/// A state saved after a draw that yielded no value (a column flat over the
/// pool) goes on without drawing again until the cadence comes due.
#[test]
fn a_draw_with_no_value_is_still_a_draw_after_a_restore() {
    let mut m = CorrChange::new(CorrChangeCfg {
        span_rows: 5,
        ..cfg(3, CorrChangeKind::Window)
    })
    .unwrap();
    let flat: Vec<Vec<f64>> = noise(20, 2)
        .into_iter()
        .map(|r| vec![1.0, r[1], r[2]])
        .collect();
    run(&mut m, &flat);
    assert!(m.perm_crit.is_none() && m.perm_drawn);
    let back = CorrChange::restore(&m.state()).unwrap();
    assert!(back.perm_drawn);
    assert_eq!(saved(&back), saved(&m));
}

#[test]
fn a_withheld_flag_is_named_for_the_moved_scale_ratio() {
    let step = |pred: &[f64]| {
        let mut out = crate::Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred: pred.to_vec(),
            n_eff: 1.0,
            extra: None,
        };
        CorrChange::new(cfg(2, CorrChangeKind::Monitor))
            .unwrap()
            .name_nulls(&mut out);
        out.withheld
    };
    assert_eq!(step(&[1.0, 2.0, f64::NAN]), crate::Reason::ScaleRatioMoved);
    assert_eq!(step(&[1.0, 2.0, 0.0]), crate::Reason::None);
}

#[test]
fn the_output_count_is_five_and_one_more_for_n_flagged() {
    for (emit, n) in [(false, 5), (true, 6)] {
        let m = CorrChange::new(CorrChangeCfg {
            emit_n_flagged: emit,
            ..cfg(2, CorrChangeKind::Monitor)
        })
        .unwrap();
        assert_eq!(crate::OnlineModel::n_outputs(&m), n);
    }
}

/// The cap, the warning flag and the held bytes of the trait: a clock form
/// reports its bytes against its cap, a row form none.
#[test]
fn the_state_cap_and_held_bytes_are_reported_for_a_clock_form_alone() {
    let mut m = CorrChange::new(clock_window(10.0)).unwrap();
    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());
    m.set_state_cap(Some(123_456));
    assert_eq!(m.cap(), 123_456);
    run(&mut m, &noise(4, 3));
    let fixed = m.held_bytes(0);
    assert_eq!(m.held_state(), Some((fixed, 123_456)));
    let per_row = 8 * 3 + std::mem::size_of::<Stamp>() as u64;
    assert_eq!(m.state_row_bytes(), Some(per_row));
    let mut plain = CorrChange::new(cfg(3, CorrChangeKind::Window)).unwrap();
    run(&mut plain, &noise(4, 3));
    assert_eq!(plain.held_state(), None);
    assert_eq!(plain.state_row_bytes(), None);
}

/// `mean(ξ²)` over `rows` and `row` by the definition.
fn mean_xi2(rows: &[Vec<f64>], row: &[f64]) -> f64 {
    let mut all = rows.to_vec();
    all.push(row.to_vec());
    let (_, xi) = pair_influence(&all);
    xi.iter().map(|v| v * v).sum::<f64>() / xi.len() as f64
}

/// The two-pass fallback for a span whose fourth moments leave the doubles is
/// the definition, at any scale of either column, at a large shared offset
/// and at either sign of the correlation.
#[test]
fn the_scaled_fallback_is_the_definition_at_every_scale() {
    let base = history(41, 2, 43);
    let (row, rows) = base.split_last().unwrap();
    for flip in [1.0, -1.0] {
        for (sa, sb, off) in [
            (1.0, 1.0, 0.0),
            (1.0, 1.0, 1e12),
            (1e80, 1.0, 0.0),
            (1.0, 1e80, 0.0),
            (1e-80, 1.0, 0.0),
            (1.0, 1e-80, 0.0),
            (1e200, 1e-200, 0.0),
        ] {
            let scale = |r: &[f64]| vec![r[0] * sa + off, flip * r[1] * sb + off];
            let scaled: Vec<Vec<f64>> = rows.iter().map(|r| scale(r)).collect();
            let last = scale(row);
            // What the offset rounded away is not the fallback's to keep.
            let unscaled = |r: &[f64]| vec![(r[0] - off) / sa, (r[1] - off) / sb];
            let want = mean_xi2(
                &scaled.iter().map(|r| unscaled(r)).collect::<Vec<_>>(),
                &unscaled(&last),
            );
            let got = CorrChange::mon_xi2_scaled(&scaled, &last, 0, 1);
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "{sa:e} {sb:e} {off:e} {flip}: {got} vs {want}"
            );
        }
    }
}

/// A column whose values average the first row's, so the centred mean is 0:
/// the deviations are taken about it and not divided by it.
#[test]
fn the_scaled_fallback_keeps_a_column_whose_centred_mean_is_zero() {
    let column = |seed: u64| {
        let mut v = vec![0.0];
        for (i, z) in history(10, 1, seed).iter().enumerate() {
            let x = (z[0] * 8.0).round() + 1.0 + i as f64;
            v.push(x);
            v.push(-x);
        }
        v
    };
    let (x, y) = (column(1), column(2));
    let mut rows: Vec<Vec<f64>> = x.iter().zip(&y).map(|(&a, &b)| vec![a, b]).collect();
    // Order the second column so the pair is correlated.
    rows.swap(1, 3);
    let row = rows.pop().unwrap();
    let got = CorrChange::mon_xi2_scaled(&rows, &row, 0, 1);
    let want = mean_xi2(&rows, &row);
    assert!((got - want).abs() <= 1e-9 * want, "{got} vs {want}");
}

/// No spread in a column, no influence.
#[test]
fn the_scaled_fallback_has_no_value_for_a_constant_or_non_finite_column() {
    let rows = history(12, 2, 3);
    for bad in [vec![5.0; 13], vec![0.0; 13], vec![f64::INFINITY; 13]] {
        let all: Vec<Vec<f64>> = rows.iter().zip(&bad).map(|(r, &a)| vec![a, r[1]]).collect();
        let row = vec![bad[12], 1.0];
        assert!(CorrChange::mon_xi2_scaled(&all, &row, 0, 1).is_nan());
        assert!(CorrChange::mon_xi2_scaled(&all, &row, 1, 0).is_nan());
    }
}

/// `scalar`'s detector divides by the pooled variance, and has no reading
/// where that is not a positive finite number.
#[test]
fn a_pooled_variance_of_zero_or_past_the_doubles_has_no_reading() {
    let m = 60;
    let (model, good) = begun_scalar(m, &scalar_history(m, 47));
    let mut mon = good.clone();
    mon.rows = vec![vec![5.0]; 3];
    mon.mean = vec![5.0];
    mon.m2 = vec![0.0];
    let row = [9.0];
    let (stat, _) = model.sequential_stat(&mon, &row);
    assert!(stat.is_finite() && stat > 0.0, "{stat}");
    for ratio in [0.0, f64::INFINITY] {
        mon.ac_h[0] = ratio;
        let (stat, at) = model.sequential_stat(&mon, &row);
        assert!(stat.is_nan() && at == 0, "{ratio}: {stat}");
    }
}

/// A two-column `sequential` period (history `m`, boundary exponent 0.2)
/// with `rows` monitored.
fn monitored(m: usize, rows: &[[f64; 2]]) -> (CorrChange, Monitoring) {
    let c = CorrChangeCfg {
        span_rows: m,
        monitor_rows: 1000,
        boundary_gamma: 0.2,
        ..cfg(2, CorrChangeKind::Sequential)
    };
    let mut model = CorrChange::new(c).unwrap();
    let mon = model.begin_monitoring(&history(m, 2, 53));
    model.monitoring = Some(mon);
    for r in rows {
        model.advance_sequential(r.to_vec(), false, None);
    }
    let mon = model.monitoring.clone().expect("still monitoring");
    (model, mon)
}

/// Monitored rows that are collinear have no fourth moments to read, and the
/// detector keeps the history's scale: `(k − 3)/√(m − 3) · |z_k − z_h|`
/// over `√(var_h · ratio_h)`, the boundary at `b = (k − 3)/(m − 3)` and the
/// inflation at the history's information alone.
#[test]
fn collinear_monitored_rows_read_the_historys_scale() {
    let m = 60;
    let rows: Vec<[f64; 2]> = (0..9).map(|i| [f64::from(i), f64::from(i)]).collect();
    let (model, mon) = monitored(m, &rows);
    let next = [9.0, 9.0];
    let k = 10.0_f64;
    let (info, info_h) = (k - 3.0, m as f64 - 3.0);
    let cap = 1.0 - 0.5 / k;
    let z = cap.atanh() - mon.z_level[0].clamp(-cap.atanh(), cap.atanh());
    let b = info / info_h;
    let w = (1.0 + b) * (b / (1.0 + b)).powf(0.2);
    let pool = mon.var0_h[0] * mon.ac_h[0];
    let want = info / info_h.sqrt() * z.abs() / pool.sqrt() / w / mon.infl_for(0, info_h, 0.0);
    let (got, at) = model.sequential_stat(&mon, &next);
    assert_eq!(at, 0);
    assert!(close(got, want), "{got} vs {want}");
}

/// A pair has no reading where its history's variance or ratio is not a
/// positive finite number, or its monitored correlation is none.
#[test]
fn a_pair_without_a_positive_finite_scale_has_no_ratio() {
    let m = 60;
    let rows: Vec<[f64; 2]> = history(8, 2, 59).iter().map(|r| [r[0], r[1]]).collect();
    let (model, good) = monitored(m, &rows);
    let next = [0.3, -0.8];
    assert!(model.sequential_stat(&good, &next).0.is_finite());
    let stat = |f: &dyn Fn(&mut Monitoring)| {
        let mut mon = good.clone();
        f(&mut mon);
        model.sequential_stat(&mon, &next).0
    };
    // The collinear path keeps the history's scale, so a ratio of 0 has no
    // reading there either.
    let collinear: Vec<[f64; 2]> = (0..9).map(|i| [f64::from(i), f64::from(i)]).collect();
    let (model_c, mut mon_c) = monitored(m, &collinear);
    mon_c.ac_h[0] = 0.0;
    assert!(model_c.sequential_stat(&mon_c, &[9.0, 9.0]).0.is_nan());
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(stat(&|m| m.var0_h[0] = bad).is_nan(), "var {bad}");
        assert!(stat(&|m| m.ac_h[0] = bad).is_nan(), "ratio {bad}");
    }
    // A monitored column with no spread has no correlation.
    let flat: Vec<[f64; 2]> = (0..8).map(|i| [1.0, f64::from(i)]).collect();
    let (model, mon) = monitored(m, &flat);
    assert!(model.sequential_stat(&mon, &[1.0, 8.0]).0.is_nan());
}

/// The pooled variance divides the statistic: past the doubles or down to 0,
/// the pair has no reading.
#[test]
fn a_pooled_scale_past_the_doubles_or_zero_has_no_ratio() {
    let m = 60;
    let rows: Vec<[f64; 2]> = history(8, 2, 61).iter().map(|r| [r[0], r[1]]).collect();
    let (model, good) = monitored(m, &rows);
    let next = [0.3, -0.8];
    let mut mon = good.clone();
    mon.var0_h[0] = 1e300;
    mon.ac_h[0] = 1e300;
    assert!(model.sequential_stat(&mon, &next).0.is_nan());
    mon.var0_h[0] = 1e-300;
    mon.ac_h[0] = 5e-324;
    assert!(model.sequential_stat(&mon, &next).0.is_nan());
}

/// A fourth-moment form that comes out below 0 is recomputed from the rows.
#[test]
fn a_negative_fast_moment_is_recomputed_from_the_rows() {
    let m = 60;
    let rows: Vec<[f64; 2]> = history(8, 2, 67).iter().map(|r| [r[0], r[1]]).collect();
    let (model, good) = monitored(m, &rows);
    let next = [0.3, -0.8];
    let want = model.sequential_stat(&good, &next).0;
    assert!(want.is_finite());
    let mut mon = good.clone();
    mon.m22[0] = -1e9;
    let got = model.sequential_stat(&mon, &next).0;
    assert!((got - want).abs() <= 1e-6 * want, "{got} vs {want}");
}

const SEC: i128 = 1_000_000_000;

/// Step `x` at `t` seconds on a clock, `last` the previous row's time.
fn step_at(m: &mut CorrChange, x: &[f64], t: i128, last: &mut i128) -> crate::Step {
    m.stamp_next(Stamp::Ns(t * SEC));
    let out = m.step(x, &[], (t - *last) as f64, 1.0);
    *last = t;
    out
}

/// A pair's Fisher `z` has no variance on three rows: a clock history of
/// three rows reads nothing, at any row of its period.
#[test]
fn a_history_of_three_rows_reads_nothing_in_its_period() {
    let c = CorrChangeCfg {
        span_rows: 0,
        span_clock: Some(10.0),
        monitor_clock: Some(1000.0),
        ..cfg(2, CorrChangeKind::Sequential)
    };
    let mut m = CorrChange::new(c).unwrap();
    let rows = history(12, 2, 71);
    let mut last = 0;
    for (x, t) in rows.iter().zip([0, 5, 10]) {
        step_at(&mut m, x, t, &mut last);
    }
    assert_eq!(m.monitoring.as_ref().map(|p| p.rows_of(&m.cfg).0), Some(3));
    for (i, x) in rows[3..].iter().enumerate() {
        let out = step_at(&mut m, x, 11 + i as i128, &mut last);
        assert!(
            out.pred.iter().all(|v| v.is_nan()),
            "row {i}: {:?}",
            out.pred
        );
    }
}

/// A monitoring period ends at its span of the clock, however few rows
/// reach it.
#[test]
fn a_clock_period_ends_at_its_span_of_the_clock() {
    let c = CorrChangeCfg {
        span_rows: 0,
        span_clock: Some(20.0),
        monitor_clock: Some(40.0),
        ..cfg(2, CorrChangeKind::Sequential)
    };
    let mut m = CorrChange::new(c).unwrap();
    let rows = history(60, 2, 73);
    let mut last = 0;
    // A history a row a second.
    for t in 0..=20 {
        step_at(&mut m, &rows[t as usize], t, &mut last);
    }
    assert!(m.monitoring.is_some());
    // The monitored rows one every ten seconds: the fifth reaches 40 seconds
    // from the first, far short of the planned count.
    let planned = m.monitoring.as_ref().unwrap().rows_of(&m.cfg).1;
    assert!(planned > 5, "{planned}");
    for (i, t) in [21, 31, 41, 51].into_iter().enumerate() {
        step_at(&mut m, &rows[21 + i], t, &mut last);
        assert!(m.monitoring.is_some(), "at {t}");
    }
    step_at(&mut m, &rows[25], 61, &mut last);
    assert!(m.monitoring.is_none());
}

/// Wied and Galeano's date of a change, `n + 1 − k̂`, by its definition:
/// `k̂ = argmax_j j·|ρ̂_j − ρ̂_n|` over the monitored rows, a prefix of three
/// rows or fewer having no correlation and each bounded at `1 − 1/(2j)`.
fn since_change_longhand(rows: &[Vec<f64>]) -> f64 {
    let n = rows.len();
    let corr = |j: usize| {
        let (x, y): (Vec<f64>, Vec<f64>) = rows[..j].iter().map(|r| (r[0], r[1])).unzip();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / j as f64;
        let (mx, my) = (mean(&x), mean(&y));
        let s = |a: &[f64], ma: f64, b: &[f64], mb: f64| {
            a.iter()
                .zip(b)
                .map(|(p, q)| (p - ma) * (q - mb))
                .sum::<f64>()
        };
        let cap = 1.0 - 0.5 / j as f64;
        (s(&x, mx, &y, my) / (s(&x, mx, &x, mx) * s(&y, my, &y, my)).sqrt()).clamp(-cap, cap)
    };
    let last = corr(n);
    let (mut best, mut k_hat) = (f64::NEG_INFINITY, 0);
    for j in 4..=n {
        let score = j as f64 * (corr(j) - last).abs();
        if score.is_finite() && score > best {
            (best, k_hat) = (score, j);
        }
    }
    (n + 1 - k_hat) as f64
}

#[test]
fn since_change_is_the_argmax_over_prefixes_of_four_rows_and_more() {
    let (model, good) = monitored(60, &[]);
    let pairs = |v: &[(i32, i32)]| {
        v.iter()
            .map(|&(a, b)| vec![f64::from(a), f64::from(b)])
            .collect::<Vec<_>>()
    };
    let cases = [
        // Anti-correlated for three rows, then correlated for good: a prefix
        // of three would score far above the rest.
        pairs(&[
            (-1, 1),
            (0, 0),
            (1, -1),
            (10, 10),
            (-10, -10),
            (9, 9),
            (-9, -9),
        ]),
        // A collinear prefix, capped by its rows' resolution.
        pairs(&[
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
            (4, -4),
            (-2, 5),
            (5, -3),
            (-6, 2),
        ]),
        pairs(&[
            (1, 1),
            (-1, -1),
            (2, 2),
            (-2, -2),
            (1, -1),
            (3, -3),
            (-3, 3),
            (2, -2),
            (1, -2),
        ]),
        pairs(&[
            (0, 1),
            (2, 2),
            (5, 5),
            (1, 0),
            (4, 4),
            (-5, -5),
            (3, -2),
            (-2, 3),
            (6, -4),
        ]),
    ];
    for (i, rows) in cases.into_iter().enumerate() {
        let mut mon = good.clone();
        mon.rows = rows.clone();
        let got = model.sequential_since_change(&mon, 0);
        assert_eq!(got, since_change_longhand(&rows), "case {i}");
    }
}

/// `scalar` reads a standardised row whose squares pass the doubles from the
/// sums at a power of two, down to a variance of the smallest normal double;
/// a subnormal variance gives no estimate.
#[test]
fn scalarise_keeps_a_normal_variance_and_refuses_a_subnormal_one() {
    let c = CorrChangeCfg {
        scalar: true,
        ..cfg(2, CorrChangeKind::Monitor)
    };
    let read = |half: f64| {
        let mut m = CorrChange::new(c.clone()).unwrap();
        for v in [half, -half] {
            m.diag.update(&[v, v], 1.0, 1.0);
        }
        // Standardised to about 1e160: the squares overflow.
        m.scalarise(&[1.5e6, -1.5e6])
    };
    let half = 2f64.powi(-511);
    assert_eq!(half * half, f64::MIN_POSITIVE);
    assert_eq!(read(half), -1.0);
    assert!(read(half / 2.0).is_nan());
}

/// A permutation draw needs both windows: with one empty it draws nothing,
/// and leaves the generator where it was.
#[test]
fn an_empty_window_draws_no_permutations() {
    let mut m = CorrChange::new(clock_window(10.0)).unwrap();
    run(&mut m, &noise(12, 79));
    let n = m.ring.len();
    let before = m.rng.clone();
    for n1 in [0, n, n + 1] {
        assert_eq!(m.permutation_crit(n1), None, "n1={n1}");
        assert_eq!(m.rng, before, "n1={n1}");
    }
    assert!(m.permutation_crit(n / 2).is_some());
    assert_ne!(m.rng, before);
}

#[test]
fn a_window_of_one_row_has_no_critical_value() {
    let mut m = CorrChange::new(clock_window(10.0)).unwrap();
    m.perm_crit = Some(1.5);
    m.perm_counts = None;
    for (n1, n2, want) in [
        (0, 10, None),
        (1, 10, None),
        (10, 1, None),
        (10, 0, None),
        (2, 10, Some(1.5)),
        (10, 2, Some(1.5)),
    ] {
        assert_eq!(m.perm_crit_for(n1, n2), want, "{n1} {n2}");
    }
}

/// The `monitor` pair `(a, b)` by its definition: the CUSUM of `ξ` over the
/// Bartlett deviation at `gamma`, the row its maximum is first at, and the
/// same CUSUM of the scales' `x̃² − ỹ²`.
fn pair_longhand(rows: &[Vec<f64>], a: usize, b: usize, gamma: usize) -> (f64, usize, f64) {
    let pair: Vec<Vec<f64>> = rows.iter().map(|r| vec![r[a], r[b]]).collect();
    let (_, xi) = pair_influence(&pair);
    let m = pair.len() as f64;
    let col = |c: usize| {
        let mean = pair.iter().map(|r| r[c]).sum::<f64>() / m;
        let sd = (pair.iter().map(|r| (r[c] - mean).powi(2)).sum::<f64>() / m).sqrt();
        pair.iter().map(|r| (r[c] - mean) / sd).collect::<Vec<_>>()
    };
    let d: Vec<f64> = col(0)
        .iter()
        .zip(col(1))
        .map(|(u, v)| u * u - v * v)
        .collect();
    let cusum = |s: &[f64]| {
        let (mut run, mut best, mut at) = (0.0, 0.0, 0);
        for (i, v) in s.iter().enumerate() {
            run += v;
            if f64::abs(run) > best {
                (best, at) = (run.abs(), i + 1);
            }
        }
        (best / (m.sqrt() * lrv(s, gamma).sqrt()), at)
    };
    let (stat, at) = cusum(&xi);
    (stat, at, cusum(&d).0)
}

/// Three columns where column 2 joins column 0 late, and column 1 early and
/// weakly, so two pairs flag and the later one has the larger statistic.
fn two_breaks(t: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut z = normals(seed);
    (0..t)
        .map(|i| {
            let (a, b, c) = (z(), z(), z());
            let y = if i < t / 4 { b } else { 0.75 * a + 0.66 * b };
            let w = if i < 3 * t / 5 {
                c
            } else {
                0.95 * a + 0.31 * c
            };
            vec![a, y, w]
        })
        .collect()
}

#[test]
fn a_monitor_flag_is_dated_from_the_pair_with_the_largest_statistic() {
    let t = 400;
    for (adjust, seed) in [
        ("bonferroni", 83u64),
        ("holm", 83),
        ("bonferroni", 89),
        ("holm", 89),
    ] {
        let c = CorrChangeCfg {
            span_rows: t,
            alpha_adjust: adjust.into(),
            emit_n_flagged: true,
            ..cfg(3, CorrChangeKind::Monitor)
        };
        let mut m = CorrChange::new(c).unwrap();
        let rows = two_breaks(t, seed);
        let mut out = Vec::new();
        for r in &rows {
            out = m.step(r, &[], 1.0, 1.0).pred;
        }
        let gamma = (t as f64).ln().floor() as usize;
        let pairs: Vec<_> = [(0, 1), (0, 2), (1, 2)]
            .iter()
            .map(|&(a, b)| pair_longhand(&rows, a, b, gamma))
            .collect();
        let crit = out[1];
        let max = pairs.iter().map(|p| p.0).fold(0.0, f64::max);
        assert!(close(out[0], max), "{adjust} {seed}: {} {pairs:?}", out[0]);
        // The pairs over the critical value with a steady scale ratio.
        let over: Vec<_> = pairs.iter().filter(|p| p.0 > crit && p.2 <= crit).collect();
        let top = *over.iter().max_by(|x, y| x.0.total_cmp(&y.0)).unwrap();
        assert!(over.len() >= 2 && over[0].0 < top.0, "{seed}: {over:?}");
        assert_eq!(out[2], 1.0, "{adjust} {seed}");
        assert_eq!(out[4], (t - top.1) as f64, "{adjust} {seed}: {pairs:?}");
        if adjust == "bonferroni" {
            assert_eq!(out[5], over.len() as f64, "{seed}");
        }
    }
}

fn last_step(m: &mut CorrChange, rows: &[Vec<f64>]) -> Vec<f64> {
    let mut out = Vec::new();
    for r in rows {
        out = m.step(r, &[], 1.0, 1.0).pred;
    }
    out
}

/// A report that tested nothing (a column without spread) is null in every
/// verdict slot, the number of pairs flagged included, for each kind.
#[test]
fn a_report_that_tested_nothing_has_no_verdict() {
    let flat: Vec<Vec<f64>> = noise(40, 5).into_iter().map(|r| vec![1.0, r[1]]).collect();
    let mut monitor = CorrChange::new(CorrChangeCfg {
        span_rows: 40,
        emit_n_flagged: true,
        ..cfg(2, CorrChangeKind::Monitor)
    })
    .unwrap();
    let p = last_step(&mut monitor, &flat);
    assert!(p[1].is_finite(), "{p:?}");
    assert!(p[0].is_nan() && p[2].is_nan() && p[5].is_nan(), "{p:?}");
    let mut window = CorrChange::new(CorrChangeCfg {
        span_rows: 10,
        crit: Some(0.5),
        emit_n_flagged: true,
        ..cfg(2, CorrChangeKind::Window)
    })
    .unwrap();
    let p = last_step(&mut window, &flat);
    assert_eq!(p[1], 0.5);
    assert!(p[0].is_nan() && p[2].is_nan() && p[5].is_nan(), "{p:?}");
    let mut seq = CorrChange::new(CorrChangeCfg {
        span_rows: 30,
        monitor_rows: 40,
        emit_n_flagged: true,
        ..cfg(2, CorrChangeKind::Sequential)
    })
    .unwrap();
    let rows: Vec<Vec<f64>> = noise(30, 7)
        .into_iter()
        .map(|r| vec![r[0], r[1]])
        .chain(flat.iter().take(8).cloned())
        .collect();
    let p = last_step(&mut seq, &rows);
    assert!(p[1].is_finite() && p[3].is_finite(), "{p:?}");
    assert!(p[0].is_nan() && p[2].is_nan() && p[5].is_nan(), "{p:?}");
}

/// The number of pairs over their critical values: none without a flag, one
/// for `scalar`, Holm's step-down at `alpha / (M − rank)` in order of the
/// ratios, and otherwise every ratio past the entry value.
#[test]
fn the_flagged_pairs_are_counted_by_holms_step_down() {
    let (m, k) = (100usize, 100usize);
    let ratio = 97.0 / 97.0;
    let crit_at = |share: f64| crate::boundary::sequential_crit(share, 0.0, ratio);
    let (c1, c2, c3) = (crit_at(0.05), crit_at(0.05 / 2.0), crit_at(0.05 / 3.0));
    assert!(c1 < c2 && c2 < c3);
    let model = |adjust: &str| {
        let c = CorrChangeCfg {
            span_rows: m,
            monitor_rows: k,
            alpha_adjust: adjust.into(),
            ..cfg(3, CorrChangeKind::Sequential)
        };
        CorrChange::new(c).unwrap()
    };
    let holm = model("holm");
    let mon = holm.begin_monitoring(&history(m, 3, 91));
    let count = |m_: &CorrChange, flag: bool, crit: f64, r: &[f64]| {
        m_.sequential_n_flagged(&mon, flag, crit, &mut r.to_vec())
    };
    // Rank 0 at `c3`, rank 1 at `c2`, rank 2 at `c1`.
    for (ratios, want) in [
        (vec![c3 + 1e-3, c2 + 1e-3, c1 + 1e-3], 3),
        (vec![c1 + 1e-3, c3 + 1e-3, c2 + 1e-3], 3),
        (vec![c3 + 1e-3, c2 - 1e-3, c1 + 1e-3], 1),
        (vec![c3 + 1e-3, f64::NAN, c2 + 1e-3], 2),
        (vec![c3 + 1e-3, c2 + 1e-3, c1 - 1e-3], 2),
        (vec![c3 + 1e-3, c2, c1 + 1e-3], 1),
    ] {
        assert_eq!(count(&holm, true, c3, &ratios), want, "{ratios:?}");
    }
    assert_eq!(count(&holm, false, c3, &[c3 + 1.0]), 0);
    let bonferroni = model("bonferroni");
    let over = [c3 + 1e-3, c2 + 1e-3, c3, f64::NAN, c3 + 2.0];
    assert_eq!(count(&bonferroni, true, c3, &over), 2);
    let scalar = CorrChange::new(CorrChangeCfg {
        span_rows: m,
        monitor_rows: k,
        scalar: true,
        ..cfg(3, CorrChangeKind::Sequential)
    })
    .unwrap();
    assert_eq!(count(&scalar, true, c3, &[]), 1);
}

/// Three columns where column 2 comes to follow column 1 while its scale
/// grows, past the middle of the span.
fn a_moved_ratio(t: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut z = normals(seed);
    (0..t)
        .map(|i| {
            let (a, b, c) = (z(), z(), z());
            let w = if i < t / 2 {
                c
            } else {
                2.5 * (0.95 * b + 0.31 * c)
            };
            vec![a, b, w]
        })
        .collect()
}

/// Under Holm the quadrant CUSUM of a pair whose scale moved is read from
/// that pair's columns, the last pair's here.
#[test]
fn holm_reads_a_moved_pairs_quadrant_from_its_own_columns() {
    let t = 400;
    let rows = a_moved_ratio(t, 97);
    let c = CorrChangeCfg {
        span_rows: t,
        alpha_adjust: "holm".into(),
        ..cfg(3, CorrChangeKind::Monitor)
    };
    let mut m = CorrChange::new(c).unwrap();
    let out = last_step(&mut m, &rows);
    let gamma = (t as f64).ln().floor() as usize;
    let moved = pair_longhand(&rows, 1, 2, gamma);
    let pairs: Vec<Vec<f64>> = rows.iter().map(|r| vec![r[1], r[2]]).collect();
    let (q, at) = quadrant_longhand(&pairs, gamma);
    let crit = out[1];
    assert!(
        moved.0 > crit && moved.2 > crit && q > crit,
        "{moved:?} {q} {crit}"
    );
    let steady = [(0, 1), (0, 2)]
        .iter()
        .all(|&(a, b)| pair_longhand(&rows, a, b, gamma).0 <= crit);
    assert!(steady, "no other pair flags");
    assert_eq!(out[2], 1.0);
    assert_eq!(out[4], (t - at) as f64, "{out:?}");
}

/// Under a clock form a row learned after younger ones goes among them by
/// its time, so the ring leaves the windows in time order.
#[test]
fn a_late_row_takes_its_place_in_the_window_by_its_time() {
    let mut m = CorrChange::new(clock_window(100.0)).unwrap();
    let rows = noise(5, 11);
    let mut last = 0;
    for (x, t) in rows.iter().zip([1, 2, 6, 9, 4]) {
        step_at(&mut m, x, t, &mut last);
    }
    let times: Vec<Stamp> = [1, 2, 4, 6, 9].map(|t: i128| Stamp::Ns(t * SEC)).to_vec();
    assert_eq!(m.keys.iter().copied().collect::<Vec<_>>(), times);
    let ring: Vec<&[f64]> = m.ring.iter().map(Vec::as_slice).collect();
    let want = [0, 1, 4, 2, 3].map(|i| rows[i].as_slice());
    assert_eq!(ring, want);
}

/// A held critical value is drawn again where a window's rows are past
/// twice or under half the count it was drawn over.
#[test]
fn a_value_drawn_over_very_different_windows_is_drawn_again() {
    let mut base = CorrChange::new(CorrChangeCfg {
        permute_every_rows: usize::MAX,
        ..clock_window(10.0)
    })
    .unwrap();
    let rows = noise(32, 13);
    let mut last = 0;
    for (t, x) in rows[..31].iter().enumerate() {
        step_at(&mut base, x, t as i128, &mut last);
    }
    // At the next row each window holds ten.
    for (drawn_at, redrawn) in [
        ([10, 10], false),
        ([5, 10], false),
        ([4, 10], true),
        ([7, 10], false),
        ([20, 10], false),
        ([21, 10], true),
        ([10, 4], true),
        ([10, 21], true),
        ([9, 19], false),
    ] {
        let mut m = base.clone();
        m.perm_counts = Some(drawn_at);
        let mut t = last;
        step_at(&mut m, &rows[31], 31, &mut t);
        let want = if redrawn { [10, 10] } else { drawn_at };
        assert_eq!(m.perm_counts, Some(want), "{drawn_at:?}");
    }
}

/// Under Holm the pairs are taken in order of their linear statistics, and
/// the flag is dated from the largest value among them: here a moved pair
/// (first) reads its smaller quadrant value, and the steady pair after it is
/// the larger.
#[test]
fn holm_dates_the_flag_from_the_largest_value_not_the_first() {
    let t = 400;
    let mut z = normals(17);
    let k = 0.45_f64;
    let rows: Vec<Vec<f64>> = (0..t)
        .map(|i| {
            let (a, b, c) = (z(), z(), z());
            let y = if i < t / 2 {
                b
            } else {
                k * a + (1.0 - k * k).sqrt() * b
            };
            let w = if i < t / 3 {
                c
            } else {
                1.8 * (0.95 * b + 0.31 * c)
            };
            vec![a, y, w]
        })
        .collect();
    let gamma = (t as f64).ln().floor() as usize;
    let mut m = CorrChange::new(CorrChangeCfg {
        span_rows: t,
        alpha_adjust: "holm".into(),
        ..cfg(3, CorrChangeKind::Monitor)
    })
    .unwrap();
    let out = last_step(&mut m, &rows);
    let crit = out[1];
    // Each pair's value and argmax: the linear CUSUM where its ratio held,
    // else its quadrant CUSUM.
    let mut pairs = Vec::new();
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        let (stat, at, ratio) = pair_longhand(&rows, a, b, gamma);
        if stat <= crit {
            continue;
        }
        if ratio <= crit {
            pairs.push((stat, stat, at, false));
        } else {
            let cols: Vec<Vec<f64>> = rows.iter().map(|r| vec![r[a], r[b]]).collect();
            let (q, at) = quadrant_longhand(&cols, gamma);
            if q > crit {
                pairs.push((stat, q, at, true));
            }
        }
    }
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    assert!(
        pairs.len() == 2 && pairs[0].3 && !pairs[1].3 && pairs[1].1 > pairs[0].1,
        "{pairs:?}"
    );
    assert!(pairs[0].2 != pairs[1].2, "{pairs:?}");
    assert_eq!(out[2], 1.0);
    assert_eq!(out[4], (t - pairs[1].2) as f64, "{out:?} {pairs:?}");
}

/// A column near `2e-70` with a spread of `1e-82` is anchored and not
/// scaled, and its deviations are still read at their own size.
#[test]
fn the_scaled_fallback_keeps_a_tiny_spread_on_a_tiny_level() {
    let z = history(31, 2, 101);
    for flip in [false, true] {
        let cols = |r: &[f64]| {
            let tiny = 2e-70 + 1e-82 * r[0];
            if flip { [r[1], tiny] } else { [tiny, r[1]] }
        };
        let rows: Vec<Vec<f64>> = z.iter().map(|r| cols(r).to_vec()).collect();
        // What the doubles kept of the spread, at a size of 1.
        let read = |v: f64| (v - 2e-70) / 1e-82;
        let plain: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| {
                if flip {
                    vec![r[0], read(r[1])]
                } else {
                    vec![read(r[0]), r[1]]
                }
            })
            .collect();
        let (last, rest) = rows.split_last().unwrap();
        let (plain_last, plain_rest) = plain.split_last().unwrap();
        let want = mean_xi2(plain_rest, plain_last);
        let got = CorrChange::mon_xi2_scaled(rest, last, 0, 1);
        assert!((got - want).abs() <= 1e-9 * want, "{flip}: {got} vs {want}");
    }
}

/// Two pairs whose statistics are equal to the bit, with their maxima at
/// rows 16 and 48: the flag is dated from the first of them in the pairs'
/// order, under either adjustment.
#[test]
fn a_tie_between_two_pairs_is_dated_from_the_first() {
    let t = 64;
    let rows: Vec<Vec<f64>> = (0..t)
        .map(|i| {
            let x = if i % 2 == 0 { 1.0 } else { -1.0 };
            let y = if i < 16 { x } else { -x };
            let z = if i < 48 { -x } else { x };
            vec![x, y, z]
        })
        .collect();
    for adjust in ["bonferroni", "holm"] {
        let mut m = CorrChange::new(CorrChangeCfg {
            span_rows: t,
            bandwidth: Some(1),
            alpha_adjust: adjust.into(),
            ..cfg(3, CorrChangeKind::Monitor)
        })
        .unwrap();
        let out = last_step(&mut m, &rows);
        let first = pair_longhand(&rows, 0, 1, 1);
        let second = pair_longhand(&rows, 0, 2, 1);
        assert_eq!(first.0.to_bits(), second.0.to_bits());
        assert_eq!((first.1, second.1), (16, 48));
        assert_eq!(out[2], 1.0, "{adjust}: {out:?}");
        assert_eq!(out[4], (t - first.1) as f64, "{adjust}: {out:?}");
    }
}
