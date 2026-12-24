//! `corrchange`: the critical value's wiring, the refusal's remedy, and
//! what a `sequential` period recovers from its history (`rebuild`), each
//! against its definition written out here.

use super::*;
use crate::SplitMix64;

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
    // The figure never falls short of the value it stands for.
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
    let none: [(&str, Box<dyn Fn(&mut Monitoring)>); 10] = [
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
