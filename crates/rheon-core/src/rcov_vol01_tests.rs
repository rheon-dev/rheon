//! Tests for review 2026-12-11 `VOL-01`: two-scale de-biasing of the sparse
//! integrated variance used by `rcov`'s automatic Parzen kernel bandwidth.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(state: &mut u64) -> f64 {
    let (u, v) = (lcg(state), lcg(state));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// Independent Parzen realized kernel on raw 1-D returns with `jitter = 2`,
/// written from BNHLS (2011) directly, at each bandwidth of `hs`: the
/// autocovariances are formed once, up to the widest.
fn parzen_kernel_oracle<const N: usize>(r: &[f64], hs: [usize; N]) -> [f64; N] {
    let n = r.len();
    assert!(n >= 4);
    let mut y = Vec::with_capacity(n - 2);
    y.push(0.5 * r[0] + r[1]);
    y.extend_from_slice(&r[2..n - 2]);
    y.push(r[n - 2] + 0.5 * r[n - 1]);
    let m = y.len();
    let widest = hs.into_iter().max().unwrap_or(0).min(m.saturating_sub(1));
    let gamma: Vec<f64> = (0..=widest)
        .map(|lag| {
            y[lag..]
                .iter()
                .zip(&y[..m - lag])
                .map(|(&a, &b)| a * b)
                .sum()
        })
        .collect();
    hs.map(|h| {
        let mut acc = gamma[0];
        for (lag, g) in gamma.iter().enumerate().take(h + 1).skip(1) {
            acc += 2.0 * parzen(lag as f64 / (h as f64 + 1.0)) * g;
        }
        acc
    })
}

/// The automatic Parzen kernel of one feature over a block of `n` returns.
fn auto_cfg(n: usize) -> RcovCfg {
    RcovCfg {
        n_features: 1,
        kind: RcovKind::Kernel,
        kernel: "parzen".into(),
        bandwidth: None,
        jitter: 2,
        theta: 1.0,
        psd: false,
        block_rows: Some(n),
        max_bandwidth: None,
        preavg_rows: None,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: None,
    }
}

/// An efficient price of integrated variance 1 observed with iid noise of
/// standard deviation `noise_sd`: its `n` returns.
fn noisy_returns(rng: &mut u64, n: usize, noise_sd: f64) -> Vec<f64> {
    let eff_sd = (1.0 / n as f64).sqrt();
    let mut eff_p = 0.0;
    let mut prev_obs = noise_sd * normal(rng);
    (0..n)
        .map(|_| {
            eff_p += eff_sd * normal(rng);
            let obs = eff_p + noise_sd * normal(rng);
            let r = obs - prev_obs;
            prev_obs = obs;
            r
        })
        .collect()
}

/// A model of `cfg` fed `rets`.
fn fed(cfg: RcovCfg, rets: &[f64]) -> Rcov {
    let mut m = Rcov::new(cfg).unwrap();
    for &r in rets {
        m.push(&[r]);
    }
    m
}

/// The default iv floor, or none.
fn estimate_with(m: &mut Rcov, iv_floor: Option<f64>) -> RcovEstimate {
    m.cfg.iv_floor = iv_floor;
    m.estimate()
}

/// `paths` noisy blocks of `n` returns at noise variance `xi2`: BNHLS's
/// optimal `H` at the true `xi`, the automatic bandwidth's mean, the kernel
/// estimate's mean, the hand kernel's at the true `H`, and the widest gap
/// between the estimate and the hand kernel at its own bandwidth.
///
/// The automatic ring holds `c* n^(3/5)` lags, 1,461 at 23,400 rows, a lag a
/// row each: the models here hold `3 H` and some, which every bandwidth
/// chosen is under, and the first path's estimate is the automatic ring's.
fn run_noise_cell(n: usize, xi2: f64, paths: usize, seed: u64) -> (f64, f64, f64, f64, f64) {
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let noise_sd = xi2.sqrt();
    let n_eff = (n - 2) as f64;
    let h_true = (parzen_c_star() * xi2.powf(0.4) * n_eff.powf(0.6)).ceil();
    let ring = 3 * h_true as usize + 50;

    let mut sum_h = 0.0;
    let mut sum_rk = 0.0;
    let mut sum_oracle = 0.0;
    let mut max_oracle_gap = 0.0f64;

    for path in 0..paths {
        let rets = noisy_returns(&mut rng, n, noise_sd);
        let cfg = RcovCfg {
            max_bandwidth: Some(ring),
            ..auto_cfg(n)
        };
        let est = fed(cfg, &rets).estimate();
        if path == 0 {
            assert_eq!(est, fed(auto_cfg(n), &rets).estimate(), "n={n}, xi2={xi2}");
        }
        let h_used = est.bandwidth_used.unwrap() as usize;
        assert!(h_used < ring, "n={n}, xi2={xi2}: H {h_used} at the ring");
        let rk = est.rcov.unwrap()[0];
        let [rk_check, at_true] = parzen_kernel_oracle(&rets, [h_used, h_true as usize]);
        let rel_gap = (rk - rk_check).abs() / rk_check.abs().max(1.0);
        max_oracle_gap = max_oracle_gap.max(rel_gap);

        sum_h += h_used as f64;
        sum_rk += rk;
        sum_oracle += at_true;
    }

    let p = paths as f64;
    (
        h_true,
        sum_h / p,
        sum_rk / p,
        sum_oracle / p,
        max_oracle_gap,
    )
}

/// The automatic bandwidth's claims at one noise variance: the kernel is the
/// hand kernel, its mean is within 5% of the one at the true `H` (and of the
/// integrated variance where the noise is small), and its bandwidth is within
/// 10% of BNHLS's where the noise is large.
fn tracks_bnhls(n: usize, xi2: f64, paths: usize, idx: u64) {
    let (h_true, h_mean, rk_mean, oracle_mean, max_gap) =
        run_noise_cell(n, xi2, paths, (n as u64) * 10 + idx);
    assert!(
        max_gap <= 1e-12,
        "n={n}, xi2={xi2}: Parzen kernel differs from hand oracle by {max_gap:.3e}"
    );
    // Against the oracle Parzen kernel at true H, auto-banded kernel stays within 5%.
    let vs_oracle = (rk_mean / oracle_mean - 1.0).abs();
    assert!(
        vs_oracle <= 0.05,
        "n={n}, xi2={xi2}: auto RK {rk_mean:.4} vs oracle-H RK {oracle_mean:.4} \
         (H_mean={h_mean:.1}, H_true={h_true:.0}, diff={:.2}%)",
        100.0 * vs_oracle
    );
    if xi2 <= 1e-3 {
        assert!(
            (rk_mean - 1.0).abs() <= 0.05,
            "n={n}, xi2={xi2}: RK/IV mean {rk_mean:.4} outside 5% of 1.0 (H={h_mean:.1})"
        );
    }
    if xi2 >= 1e-3 {
        // At xi2 >= 1e-3, H_mean must be within 10% of the BNHLS rule at true xi.
        let h_rel = (h_mean / h_true - 1.0).abs();
        assert!(
            h_rel <= 0.10,
            "n={n}, xi2={xi2}: H_mean={h_mean:.1} vs H_true={h_true:.0} ({:.1}% off)",
            100.0 * h_rel
        );
    }
}

#[test]
fn vol01_auto_bandwidth_tracks_bnhls_rule_at_4680_rows_in_little_noise() {
    tracks_bnhls(4_680, 1e-4, 40, 1);
}

#[test]
fn vol01_auto_bandwidth_tracks_bnhls_rule_at_4680_rows_in_noise_1e_3() {
    tracks_bnhls(4_680, 1e-3, 40, 2);
}

#[test]
fn vol01_auto_bandwidth_tracks_bnhls_rule_at_4680_rows_in_noise_1e_2() {
    tracks_bnhls(4_680, 1e-2, 40, 3);
}

#[test]
#[ignore = "extended: a statistical test, 20 paths of 23,400 rows; the 4,680-row cells hold the same code"]
fn vol01_auto_bandwidth_tracks_bnhls_rule_at_23400_rows_in_little_noise() {
    tracks_bnhls(23_400, 1e-4, 20, 1);
}

#[test]
#[ignore = "extended: a statistical test, 20 paths of 23,400 rows; the 4,680-row cells hold the same code"]
fn vol01_auto_bandwidth_tracks_bnhls_rule_at_23400_rows_in_noise_1e_3() {
    tracks_bnhls(23_400, 1e-3, 20, 2);
}

#[test]
#[ignore = "extended: a statistical test, 20 paths of 23,400 rows; the 4,680-row cells hold the same code"]
fn vol01_auto_bandwidth_tracks_bnhls_rule_at_23400_rows_in_noise_1e_2() {
    tracks_bnhls(23_400, 1e-2, 20, 3);
}

#[test]
fn vol01_iv_floor_validation_refusals() {
    let base = RcovCfg {
        n_features: 2,
        kind: RcovKind::Kernel,
        kernel: "parzen".into(),
        bandwidth: None,
        jitter: 2,
        theta: 1.0,
        psd: false,
        block_rows: Some(23_400),
        max_bandwidth: None,
        preavg_rows: None,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: None,
    };

    // Out-of-domain values refused naming `iv_floor`.
    for bad in [
        0.0,
        -0.05,
        1.0001,
        2.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let err = RcovCfg {
            iv_floor: Some(bad),
            ..base.clone()
        }
        .validate()
        .unwrap_err();
        assert!(
            err.contains("iv_floor"),
            "bad={bad}: expected refusal naming iv_floor, got: {err}"
        );
    }

    // Refused under non-kernel kinds and beside fixed `bandwidth`.
    for kind in [RcovKind::Plain, RcovKind::Preavg] {
        let err = RcovCfg {
            kind,
            iv_floor: Some(0.05),
            ..base.clone()
        }
        .validate()
        .unwrap_err();
        assert!(err.contains("iv_floor") && err.contains("kernel"), "{err}");
    }
    let err = RcovCfg {
        bandwidth: Some(10),
        iv_floor: Some(0.05),
        ..base.clone()
    }
    .validate()
    .unwrap_err();
    assert!(
        err.contains("iv_floor") && err.contains("bandwidth"),
        "{err}"
    );
}

/// An explicit `iv_floor` moves `H` down as it rises, `0.01 < 0.05 < 0.5 <
/// 1.0`, while the default, the two-step Parzen pilot, escapes the fractional
/// floor on a heavy-noise block. The floor is read at the estimate alone, so
/// one model's block is estimated under each.
#[test]
fn vol01_iv_floor_moves_the_bandwidth_and_the_default_escapes_it() {
    let n = 23_400usize;
    let mut rng = 777u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let eff_sd = (1.0 / n as f64).sqrt();
    let noise_sd = 0.05f64.sqrt();
    let mut eff = [0.0, 0.0];
    let mut prev = [noise_sd * normal(&mut rng), noise_sd * normal(&mut rng)];
    let mut m = Rcov::new(RcovCfg {
        n_features: 2,
        ..auto_cfg(n)
    })
    .unwrap();
    for _ in 0..n {
        let mut r = [0.0; 2];
        for j in 0..2 {
            eff[j] += eff_sd * normal(&mut rng);
            let obs = eff[j] + noise_sd * normal(&mut rng);
            r[j] = obs - prev[j];
            prev[j] = obs;
        }
        m.push(&r);
    }

    let mut h = |floor| estimate_with(&mut m, floor).bandwidth_used.unwrap();
    let h_pilot = h(None);
    let h01 = h(Some(0.01));
    let h05 = h(Some(DEFAULT_IV_FLOOR));
    let h50 = h(Some(0.50));
    let h100 = h(Some(1.0));
    assert!(
        h01 > h05 && h05 > h50 && h50 > h100,
        "expected H(0.01) > H(0.05) > H(0.5) > H(1.0), got {h01} > {h05} > {h50} > {h100}"
    );
    // At xi^2 = 0.05, n = 23_400, true H is ~444; the 0.05 fractional floor caps
    // H around ~219 whereas the default Parzen pilot tracks the real noise ratio.
    assert!(
        h_pilot > h05 + 100,
        "expected pilot H ({h_pilot}) to rise well above 0.05 floor cap ({h05})"
    );
}

/// At `xi2 = 1e-4` (low noise) the pilot's kernel and the one under
/// `iv_floor = 1.0` have means within 1% of each other, over the same paths.
#[test]
fn vol01_iv_floor_leaves_a_quiet_blocks_kernel_mean() {
    let mut rng = 999u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let noise_sd = 1e-4f64.sqrt();
    let (mut sum_deb, mut sum_raw) = (0.0, 0.0);
    // True `H` is 14: a ring of 120 lags is past every bandwidth chosen, and
    // the first path's estimates are the automatic ring's.
    let ring = 120;
    for path in 0..40 {
        let rets = noisy_returns(&mut rng, 4_680, noise_sd);
        let mut m = fed(
            RcovCfg {
                max_bandwidth: Some(ring),
                ..auto_cfg(4_680)
            },
            &rets,
        );
        let deb = estimate_with(&mut m, None);
        let raw = estimate_with(&mut m, Some(1.0));
        if path == 0 {
            let mut full = fed(auto_cfg(4_680), &rets);
            assert_eq!(deb, estimate_with(&mut full, None));
            assert_eq!(raw, estimate_with(&mut full, Some(1.0)));
        }
        for e in [&deb, &raw] {
            assert!(e.bandwidth_used.unwrap() < ring as i64);
        }
        sum_deb += deb.rcov.unwrap()[0];
        sum_raw += raw.rcov.unwrap()[0];
    }
    let (rk_deb, rk_raw) = (sum_deb / 40.0, sum_raw / 40.0);
    assert!(
        (rk_deb / rk_raw - 1.0).abs() <= 0.01,
        "xi2=1e-4: deb={rk_deb:.4} vs raw={rk_raw:.4}"
    );
}

#[test]
fn vol01_pre_schema_74_auto_bandwidth_state_pins_raw_sparse_iv() {
    use crate::OnlineModel;

    let cfg = RcovCfg {
        n_features: 1,
        kind: RcovKind::Kernel,
        kernel: "parzen".into(),
        bandwidth: None,
        jitter: 2,
        theta: 1.0,
        psd: false,
        block_rows: Some(4_680),
        max_bandwidth: None,
        preavg_rows: None,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: None,
    };
    let mut m = Rcov::new(cfg.clone()).unwrap();
    let mut rng = 42u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let eff_sd = (1.0 / 4_680.0f64).sqrt();
    let noise_sd = 0.01f64.sqrt();
    let mut eff_p = 0.0;
    let mut prev_obs = noise_sd * normal(&mut rng);
    for _ in 0..4_680 {
        eff_p += eff_sd * normal(&mut rng);
        let obs = eff_p + noise_sd * normal(&mut rng);
        m.push(&[obs - prev_obs]);
        prev_obs = obs;
    }
    let est_new = m.estimate();
    // Simulate a state of schema 72, 2.1.0's, the last released before
    // `iv_floor` (73, which no release carried, is refused).
    let mut st = m.state();
    st.schema_version = 72;
    let restored = Rcov::restore(&st).unwrap();
    assert_eq!(restored.cfg().iv_floor, Some(1.0));
    let est_v73 = restored.estimate();
    assert!(
        est_new.bandwidth_used.unwrap() > est_v73.bandwidth_used.unwrap(),
        "new H {:?} should exceed legacy v73 H {:?}",
        est_new.bandwidth_used,
        est_v73.bandwidth_used
    );
    // Schema-74 saved state keeps de-biasing.
    let restored_74 = Rcov::restore(&m.state()).unwrap();
    assert_eq!(restored_74.estimate(), est_new);
}

/// In heavy noise `iv_floor = 0.05` pins `H` (near 218 at `n = 23_400`)
/// whatever the noise, leaving a large upward bias; the default two-step
/// Parzen pilot tracks BNHLS's optimal `H` within 12% and cuts the RMSE
/// sharply. Both are estimates of one block, the floor read there alone, in a
/// ring of `3 H / 2` and some, which every bandwidth chosen is under (the
/// first path's estimates are the automatic ring's).
fn pilot_beats_the_floor(n: usize, paths: usize, xi2: f64, seed: u64) {
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let noise_sd = xi2.sqrt();
    let h_true = (parzen_c_star() * xi2.powf(0.4) * ((n - 2) as f64).powf(0.6)).ceil();
    let ring = 3 * h_true as usize / 2 + 100;

    let mut se_pilot = 0.0;
    let mut se_floor = 0.0;
    let mut sum_h_pilot = 0.0;
    let mut sum_h_floor = 0.0;
    for path in 0..paths {
        let rets = noisy_returns(&mut rng, n, noise_sd);
        let cfg = RcovCfg {
            max_bandwidth: Some(ring),
            ..auto_cfg(n)
        };
        let mut m = fed(cfg, &rets);
        let ep = estimate_with(&mut m, None);
        let ef = estimate_with(&mut m, Some(DEFAULT_IV_FLOOR));
        if path == 0 {
            let mut full = fed(auto_cfg(n), &rets);
            assert_eq!(ep, estimate_with(&mut full, None), "xi2={xi2}");
            assert_eq!(ef, estimate_with(&mut full, Some(DEFAULT_IV_FLOOR)));
        }
        for e in [&ep, &ef] {
            let h = e.bandwidth_used.unwrap();
            assert!(h < ring as i64, "xi2={xi2}: H {h} at the ring");
        }
        se_pilot += (ep.rcov.unwrap()[0] - 1.0).powi(2);
        se_floor += (ef.rcov.unwrap()[0] - 1.0).powi(2);
        sum_h_pilot += ep.bandwidth_used.unwrap() as f64;
        sum_h_floor += ef.bandwidth_used.unwrap() as f64;
    }
    let rmse_pilot = (se_pilot / paths as f64).sqrt();
    let rmse_floor = (se_floor / paths as f64).sqrt();
    let h_pilot = sum_h_pilot / paths as f64;
    let h_floor = sum_h_floor / paths as f64;
    assert!(
        (h_pilot / h_true - 1.0).abs() <= 0.12,
        "xi2={xi2}: pilot H={h_pilot:.1} vs true H={h_true:.0} (floor H={h_floor:.1})"
    );
    assert!(
        rmse_pilot < rmse_floor * 0.85,
        "xi2={xi2}: expected pilot RMSE ({rmse_pilot:.3}) well below 0.05 floor RMSE ({rmse_floor:.3})"
    );
}

#[test]
fn rvl01_parzen_pilot_beats_the_floor_on_a_short_heavy_noise_block() {
    pilot_beats_the_floor(4_680, 4, 1e-1, 302);
}

#[test]
#[ignore = "extended: a statistical test, 16 paths of 23,400 rows; the short block holds the same code"]
fn rvl01_parzen_pilot_eliminates_heavy_noise_floor_bias_at_3e_2() {
    pilot_beats_the_floor(23_400, 16, 3e-2, 301);
}

#[test]
#[ignore = "extended: a statistical test, 16 paths of 23,400 rows; the short block holds the same code"]
fn rvl01_parzen_pilot_eliminates_heavy_noise_floor_bias_at_1e_1() {
    pilot_beats_the_floor(23_400, 16, 1e-1, 302);
}

#[test]
fn rvl02_stride_refusal_and_two_scale_small_sample_factor() {
    let base = RcovCfg {
        n_features: 1,
        kind: RcovKind::Kernel,
        kernel: "parzen".into(),
        bandwidth: None,
        jitter: 2,
        theta: 1.0,
        psd: false,
        block_rows: Some(4_680),
        max_bandwidth: None,
        preavg_rows: None,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: None,
    };

    // Automatic bandwidth refuses iv_stride <= noise_stride naming both.
    for (ns, is) in [(1, 1), (5, 5), (10, 4)] {
        let cfg = RcovCfg {
            noise_stride: ns,
            iv_stride: is,
            ..base.clone()
        };
        assert!(cfg.validate().is_ok(), "({ns}, {is}): a saved state loads");
        let err = cfg.refuse_unusable().unwrap_err();
        assert!(
            err.contains("iv_stride") && err.contains("noise_stride"),
            "({ns}, {is}): expected refusal naming both strides, got: {err}"
        );
    }
    // Fixed bandwidth and non-kernel kinds still accept arbitrary positive strides.
    assert!(
        RcovCfg {
            bandwidth: Some(5),
            noise_stride: 4,
            iv_stride: 1,
            ..base.clone()
        }
        .refuse_unusable()
        .is_ok()
    );
    for kind in [RcovKind::Plain, RcovKind::Preavg] {
        assert!(
            RcovCfg {
                kind,
                noise_stride: 4,
                iv_stride: 1,
                ..base.clone()
            }
            .refuse_unusable()
            .is_ok()
        );
    }

    // Small-sample factor `1 / (1 - n_s / n_d)` at iv_stride = 2 on xi^2 = 1e-3:
    // without the factor, IV was halved and H inflated to ~50 vs BNHLS's 36.
    let n = 4_680usize;
    let xi2 = 1e-3f64;
    let h_true = (parzen_c_star() * xi2.powf(0.4) * ((n - 2) as f64).powf(0.6)).ceil();
    let mut rng = 888u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let eff_sd = (1.0 / n as f64).sqrt();
    let noise_sd = xi2.sqrt();
    let mut sum_h = 0.0;
    let paths = 24usize;
    for _ in 0..paths {
        let mut eff_p = 0.0;
        let mut prev_obs = noise_sd * normal(&mut rng);
        let mut m = Rcov::new(RcovCfg {
            iv_stride: 2,
            iv_floor: Some(DEFAULT_IV_FLOOR),
            ..base.clone()
        })
        .unwrap();
        for _ in 0..n {
            eff_p += eff_sd * normal(&mut rng);
            let obs = eff_p + noise_sd * normal(&mut rng);
            m.push(&[obs - prev_obs]);
            prev_obs = obs;
        }
        sum_h += m.estimate().bandwidth_used.unwrap() as f64;
    }
    let h_mean = sum_h / paths as f64;
    assert!(
        (h_mean / h_true - 1.0).abs() <= 0.12,
        "iv_stride=2 with small-sample factor: H_mean={h_mean:.1} vs H_true={h_true:.0}"
    );
}
