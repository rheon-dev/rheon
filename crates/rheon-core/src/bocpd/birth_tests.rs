//! Unit tests for `bocpd` birth-level prior (`REG-01`, FABLE-B §F7).

use super::tests::{Normals, cfg, step_bits};
use super::*;
use crate::OnlineModel;

fn birth_cfg(d: usize, emission: BocpdEmission) -> BocpdCfg {
    BocpdCfg {
        emission,
        prior_mean: None,
        prior_kappa: 0.01,
        prior_scale: None,
        prior_nu: None,
        extras: Some(Box::new(BocpdCfgExtras {
            prior_level: BocpdPriorLevel::Birth,
            ..Default::default()
        })),
        ..cfg(d)
    }
}

fn dates_every_step_of_a_staircase(emission: BocpdEmission, seeds: std::ops::RangeInclusive<u64>) {
    let step_len = 150usize;
    let n_steps = 12usize;
    for seed in seeds {
        let mut rng = Normals::new(200 + seed);
        let mut m = Bocpd::new(birth_cfg(1, emission)).unwrap();
        let total = (n_steps + 1) * step_len;
        let mut modes = Vec::with_capacity(total);
        for t in 0..total {
            let level = (t / step_len) as f64 * 5.0;
            let s = m.step(&[level + rng.normal()], &[], 1.0, 1.0);
            modes.push(s.pred[1]);
        }
        for step in 1..=n_steps {
            let cut = step * step_len;
            let probe = cut + 50;
            let began = probe as f64 - modes[probe];
            assert!(
                (began - cut as f64).abs() <= 5.0,
                "{emission:?} seed={seed} step={step}: dated to {began}, expected {cut}"
            );
        }
    }
}

#[test]
fn birth_prior_dates_every_step_of_12_step_staircase_diag_seeds_1_to_2() {
    dates_every_step_of_a_staircase(BocpdEmission::Diag, 1..=2);
}

#[test]
fn birth_prior_dates_every_step_of_12_step_staircase_diag_seeds_3_to_5() {
    dates_every_step_of_a_staircase(BocpdEmission::Diag, 3..=5);
}

#[test]
fn birth_prior_dates_every_step_of_12_step_staircase_gaussian_seed_1() {
    dates_every_step_of_a_staircase(BocpdEmission::Gaussian, 1..=1);
}

#[test]
fn birth_prior_dates_every_step_of_12_step_staircase_gaussian_seed_2() {
    dates_every_step_of_a_staircase(BocpdEmission::Gaussian, 2..=2);
}

#[test]
fn birth_prior_dates_every_step_of_12_step_staircase_gaussian_seed_3() {
    dates_every_step_of_a_staircase(BocpdEmission::Gaussian, 3..=3);
}

#[test]
fn birth_prior_dates_every_step_of_12_step_staircase_gaussian_seed_4() {
    dates_every_step_of_a_staircase(BocpdEmission::Gaussian, 4..=4);
}

#[test]
fn birth_prior_dates_every_step_of_12_step_staircase_gaussian_seed_5() {
    dates_every_step_of_a_staircase(BocpdEmission::Gaussian, 5..=5);
}

#[test]
fn birth_prior_finds_4sd_shift_up_to_1000_sd() {
    for level_sd in [0.0f64, 10.0, 30.0, 100.0, 1000.0] {
        let mut rng = Normals::new(300 + level_sd as u64);
        let climbs = if level_sd > 0.0 {
            (level_sd / 25.0).ceil() as usize
        } else {
            0
        };
        let climb_rows = climbs * 50;
        let cut = climb_rows + 200;
        let total = climb_rows + 400;
        let mut m = Bocpd::new(birth_cfg(1, BocpdEmission::Diag)).unwrap();
        let mut modes = Vec::with_capacity(total);
        for t in 0..total {
            let mut level = if climbs > 0 {
                let step = (t / 50).min(climbs);
                step as f64 * (level_sd / climbs as f64)
            } else {
                0.0
            };
            if t >= cut {
                level += 4.0;
            }
            let s = m.step(&[level + rng.normal()], &[], 1.0, 1.0);
            modes.push(s.pred[1]);
        }
        let probe = cut + 50;
        let began = probe as f64 - modes[probe];
        assert!(
            (began - cut as f64).abs() <= 5.0,
            "level={level_sd} sd: +4 sd shift at {cut} dated to {began}"
        );
    }
}

fn quiet_restarts_are_not_above_the_fixed_baselines(seeds: std::ops::RangeInclusive<u64>) {
    let mut birth_restarts = 0usize;
    let mut fixed_restarts = 0usize;
    for seed in seeds {
        let mut rng = Normals::new(500 + seed);
        let xs: Vec<f64> = (0..2_000).map(|_| rng.normal()).collect();
        let mut mb = Bocpd::new(birth_cfg(1, BocpdEmission::Diag)).unwrap();
        let mut mf = Bocpd::new(BocpdCfg {
            prior_mean: None,
            prior_scale: None,
            prior_kappa: 1.0,
            ..cfg(1)
        })
        .unwrap();
        let mut prev_b = f64::NAN;
        let mut prev_f = f64::NAN;
        for (t, &x) in xs.iter().enumerate() {
            let sb = mb.step(&[x], &[], 1.0, 1.0).pred[1];
            let sf = mf.step(&[x], &[], 1.0, 1.0).pred[1];
            if t > 30 {
                if sb - prev_b < -10.0 {
                    birth_restarts += 1;
                }
                if sf - prev_f < -10.0 {
                    fixed_restarts += 1;
                }
            }
            prev_b = sb;
            prev_f = sf;
        }
    }
    assert!(
        birth_restarts <= fixed_restarts,
        "birth quiet restarts ({birth_restarts}) exceeded fixed kappa=1 ({fixed_restarts})"
    );
}

#[test]
fn birth_prior_quiet_restarts_are_not_above_fixed_baseline_seeds_1_to_4() {
    quiet_restarts_are_not_above_the_fixed_baselines(1..=4);
}

#[test]
fn birth_prior_quiet_restarts_are_not_above_fixed_baseline_seeds_5_to_8() {
    quiet_restarts_are_not_above_the_fixed_baselines(5..=8);
}

#[test]
fn birth_prior_quiet_restarts_are_not_above_fixed_baseline_seeds_9_to_12() {
    quiet_restarts_are_not_above_the_fixed_baselines(9..=12);
}

#[test]
fn birth_prior_quiet_restarts_are_not_above_fixed_baseline_seeds_13_to_16() {
    quiet_restarts_are_not_above_the_fixed_baselines(13..=16);
}

#[test]
fn birth_prior_quiet_restarts_are_not_above_fixed_baseline_seeds_17_to_20() {
    quiet_restarts_are_not_above_the_fixed_baselines(17..=20);
}

#[test]
fn birth_prior_is_shift_invariant_across_emissions() {
    let mut rng = Normals::new(77);
    let rows: Vec<[f64; 2]> = (0..350)
        .map(|t| {
            let s = if t >= 220 {
                [9.0, 1.0]
            } else if t >= 120 {
                [4.0, -3.0]
            } else {
                [0.0, 0.0]
            };
            [s[0] + rng.normal(), s[1] + rng.normal()]
        })
        .collect();
    let cfgs = [
        birth_cfg(2, BocpdEmission::Diag),
        birth_cfg(2, BocpdEmission::Gaussian),
        BocpdCfg {
            emission: BocpdEmission::KnownVariance,
            prior_mean: None,
            prior_kappa: 0.01,
            prior_scale: None,
            prior_nu: None,
            extras: Some(Box::new(BocpdCfgExtras {
                obs_var: Some(vec![1.0, 1.0]),
                prior_level: BocpdPriorLevel::Birth,
                ..Default::default()
            })),
            ..cfg(2)
        },
    ];
    for c in cfgs {
        let mut base = Bocpd::new(c.clone()).unwrap();
        let mut shifted = Bocpd::new(c.clone()).unwrap();
        for (t, r) in rows.iter().enumerate() {
            let a = base.step(r, &[], 1.0, 1.0);
            let b = shifted.step(&[r[0] + 1e6, r[1] - 5e5], &[], 1.0, 1.0);
            if a.pred[0].is_finite() {
                assert!(
                    (a.pred[0] - b.pred[0]).abs() < 1e-9,
                    "{:?} row {t}: p_change {} vs {}",
                    c.emission,
                    a.pred[0],
                    b.pred[0]
                );
                assert_eq!(a.pred[1], b.pred[1], "{:?} row {t}: run_mode", c.emission);
            }
        }
    }
}

#[test]
fn birth_prior_matches_between_per_row_and_clock_hazard_on_regular_steps() {
    let mut rng = Normals::new(88);
    let tau = 250.0f64;
    let h = 1.0 - (-1.0 / tau).exp();
    let hazard_rows = 1.0 / h;
    let mut per_row = Bocpd::new(BocpdCfg {
        hazard: hazard_rows,
        ..birth_cfg(2, BocpdEmission::Diag)
    })
    .unwrap();
    let mut on_clock = Bocpd::new(BocpdCfg {
        hazard: tau,
        hazard_on_clock: true,
        ..birth_cfg(2, BocpdEmission::Diag)
    })
    .unwrap();
    for t in 0..300 {
        let shift = if t >= 150 { 5.0 } else { 0.0 };
        let x = [shift + rng.normal(), -shift + rng.normal()];
        let a = per_row.step(&x, &[], 1.0, 1.0);
        let b = on_clock.step(&x, &[], 1.0, 1.0);
        if a.pred[0].is_finite() {
            let want_rows = h + (1.0 - h) * b.pred[0];
            assert!((a.pred[0] - want_rows).abs() < 1e-12, "row {t}");
            assert_eq!(a.pred[1], b.pred[1], "row {t}: run_mode");
            assert!((a.pred[3] - b.pred[3]).abs() < 1e-12, "row {t}: pred_0");
            assert!((a.pred[5] - b.pred[5]).abs() < 1e-12, "row {t}: loglik");
        }
    }
}

#[test]
fn birth_prior_save_and_restore_continues_to_the_bit() {
    let mut rng = Normals::new(99);
    let rows: Vec<[f64; 2]> = (0..300)
        .map(|t| {
            let s = if t >= 150 { 5.0 } else { 0.0 };
            [s + rng.normal(), -s + rng.normal()]
        })
        .collect();
    for c in [
        birth_cfg(2, BocpdEmission::Diag),
        birth_cfg(2, BocpdEmission::Gaussian),
        BocpdCfg {
            emission: BocpdEmission::KnownVariance,
            prior_mean: None,
            prior_kappa: 0.01,
            prior_scale: None,
            prior_nu: None,
            extras: Some(Box::new(BocpdCfgExtras {
                obs_var: Some(vec![1.0, 1.0]),
                prior_level: BocpdPriorLevel::Birth,
                ..Default::default()
            })),
            ..cfg(2)
        },
    ] {
        let mut a = Bocpd::new(c.clone()).unwrap();
        for r in &rows[..120] {
            a.step(r, &[], 1.0, 1.0);
        }
        let saved = rmp_serde::to_vec_named(&a.state()).unwrap();
        let st: crate::State = rmp_serde::from_slice(&saved).unwrap();
        let mut b = Bocpd::restore(&st).unwrap();
        for (i, r) in rows[120..].iter().enumerate() {
            let sa = a.step(r, &[], 1.0, 1.0);
            let sb = b.step(r, &[], 1.0, 1.0);
            assert_eq!(step_bits(&sa), step_bits(&sb), "{:?} step {i}", c.emission);
        }
    }
}

#[test]
fn birth_prior_refuses_explicit_mean_prior_and_damaged_prior_mean() {
    let err = Bocpd::new(BocpdCfg {
        prior_mean: Some(vec![0.0]),
        ..birth_cfg(1, BocpdEmission::Diag)
    })
    .unwrap_err();
    assert!(
        err.contains("prior_level") && err.contains("mean_prior"),
        "{err}"
    );

    // Damaged state: wrong prior_mean length or NaN prior_mean is refused.
    let mut m = Bocpd::new(birth_cfg(2, BocpdEmission::Diag)).unwrap();
    let mut rng = Normals::new(101);
    for _ in 0..20 {
        m.step(&[rng.normal(), rng.normal()], &[], 1.0, 1.0);
    }
    let mut bad_len = m.clone();
    bad_len.runs[0].prior_mean.pop();
    assert!(Bocpd::restore(&bad_len.state()).is_err());

    let mut bad_nan = m.clone();
    bad_nan.runs[0].prior_mean[0] = f64::NAN;
    assert!(Bocpd::restore(&bad_nan.state()).is_err());
}

/// The newborn run's prior mean after a row is the posterior predictive mean
/// over the runs that have rows: each run's posterior mean from its own birth
/// level, weighted by its share of those runs' joint.
#[test]
fn a_newborn_run_takes_the_predictive_mean_of_the_runs_with_rows() {
    let k0 = 0.01;
    for emission in [
        BocpdEmission::Diag,
        BocpdEmission::Gaussian,
        BocpdEmission::KnownVariance,
    ] {
        let mut c = birth_cfg(2, emission);
        if emission == BocpdEmission::KnownVariance {
            c.extras = Some(Box::new(BocpdCfgExtras {
                prior_level: BocpdPriorLevel::Birth,
                obs_var: Some(vec![1.0, 4.0]),
                ..Default::default()
            }));
        }
        let mut m = Bocpd::new(c).unwrap();
        let mut g = Normals::new(17);
        for row in 0..120 {
            let level = if row < 60 { 3.0 } else { -40.0 };
            m.step(
                &[level + g.normal(), 100.0 - level + 2.0 * g.normal()],
                &[],
                1.0,
                1.0,
            );
            if m.runs.len() < 2 || m.warming() {
                continue;
            }
            let tail = &m.logjoint[1..];
            let top = tail.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = tail.iter().map(|l| (l - top).exp()).sum();
            for f in 0..2 {
                // `n/(κ₀ + n)` of the way from the run's birth level to its
                // rows' mean: under a known variance too, where the prior
                // variance of a regime's mean is `σ²/κ₀`.
                let want: f64 = tail
                    .iter()
                    .zip(&m.runs[1..])
                    .map(|(l, r)| {
                        let mean =
                            r.prior_mean[f] + r.n / (k0 + r.n) * (r.mean[f] - r.prior_mean[f]);
                        (l - top).exp() / total * mean
                    })
                    .sum();
                let got = m.runs[0].prior_mean[f];
                assert!(
                    (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                    "{emission:?} row {row} feature {f}: {got} vs {want}"
                );
            }
        }
    }
}

/// Where pruning leaves no run with rows, as on a row that is nearly surely a
/// break, the newborn run keeps the predictive mean the row was scored with.
#[test]
fn a_run_born_alone_keeps_the_rows_predictive_mean() {
    for emission in [BocpdEmission::Diag, BocpdEmission::Gaussian] {
        let c = BocpdCfg {
            hazard: 100.0,
            hazard_from_row: true,
            prune_below: 0.002,
            ..birth_cfg(1, emission)
        };
        let mut m = Bocpd::new(c).unwrap();
        let mut g = Normals::new(23);
        let mut alone = 0;
        for row in 0..60 {
            // Every tenth row's chance of a break after it is 0.999.
            let hazard = if row % 10 == 9 { 1.001 } else { 20.0 };
            let level = if row < 25 { 5.0 } else { 6.0 };
            let s = m.step(&[level + g.normal()], &[Some(hazard)], 1.0, 1.0);
            if m.warming() || m.runs.len() > 1 || !s.pred[3].is_finite() {
                continue;
            }
            alone += 1;
            let got = m.runs[0].prior_mean[0];
            assert!(
                (got - s.pred[3]).abs() <= 1e-12 * got.abs().max(1.0),
                "row {row}: {got} vs {}",
                s.pred[3]
            );
        }
        assert!(alone >= 4, "{alone}");
    }
}

/// The mean is taken about the most probable run's, so a run of negligible
/// mass far away cannot cost it its digits.
#[test]
fn a_far_run_of_no_mass_does_not_cost_the_birth_level_its_digits() {
    let mut m = Bocpd::new(birth_cfg(1, BocpdEmission::Diag)).unwrap();
    // A run of so much weight that its posterior mean is its rows' mean.
    let run = |born: f64, mean: f64| {
        let mut r = Run::new_for(1, BocpdEmission::Diag, true);
        (r.len, r.n) = (5.0, 1e12);
        r.mean[0] = mean;
        r.prior_mean[0] = born;
        r
    };
    // The far run, first after the empty one, carries `1e-30` of the mass.
    m.runs = vec![run(0.0, 0.0), run(1e30, 1e30), run(0.0, 0.1)];
    m.logjoint = vec![0.0, (1e-30f64).ln(), 0.0];
    m.set_birth_prior();
    // `0.1 + 1e-30 · (1e30 − 0.1)`.
    let got = m.runs[0].prior_mean[0];
    assert!((got - 1.1).abs() < 1e-9, "{got}");
}

/// Where every run with rows has one posterior mean, that is the newborn
/// level to its last digits, however long the stream: the shares of a log
/// joint near `−10⁶` sum to 1 only to about `1e-10`, which is taken of the
/// runs' spread about the mode's mean, not of the level.
#[test]
fn runs_that_agree_give_their_level_on_a_long_stream() {
    let mut m = Bocpd::new(BocpdCfg {
        prior_kappa: 1.0,
        ..birth_cfg(1, BocpdEmission::Diag)
    })
    .unwrap();
    let run = |n: f64, born: f64, mean: f64| {
        let mut r = Run::new_for(1, BocpdEmission::Diag, true);
        (r.len, r.n) = (5.0, n);
        r.mean[0] = mean;
        r.prior_mean[0] = born;
        r
    };
    // The mode's run is one row of 2e9 born at 0, at `κ₀ = 1` half way: 1e9,
    // as the others are.
    m.runs = vec![
        run(0.0, 0.0, 0.0),
        run(1.0, 0.0, 2e9),
        run(3.0, 1e9, 1e9),
        run(7.0, 1e9, 1e9),
    ];
    m.logjoint = vec![0.0, -1e6, -1e6 - 1.1, -1e6 - 2.3];
    m.set_birth_prior();
    let got = m.runs[0].prior_mean[0];
    assert!((got - 1e9).abs() < 1e-6, "{got}");
}
