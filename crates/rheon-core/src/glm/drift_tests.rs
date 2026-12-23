//! The past rows' curvature re-read at each step's fit under the log link,
//! before the step (docs/PLAN.md task 871; the `curvature` module): exact
//! where the fit moves its level, and the one-pass fit then follows
//! the decayed likelihood's maximum, `GLM(freq_weights = λ^age)`, under a
//! drifting level. Each test failed with the curvature frozen at the fit
//! that scored each row (`work.frozen_curvature`).

use super::prox_tests::{normal, poisson_draw, tweedie_draw};
use super::*;
use crate::oracle;

const NF: usize = 2;

fn spec(family: GlmFamily, power: f64, half_life: f64) -> GlmCfg {
    GlmCfg {
        n_features: NF,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        family,
        link: GlmLink::Log,
        var_power: power,
        ridge: 1.0,
        min_weight: 0.0,
        refit_rows: 0,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: true,
        standardize: Some(true),
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: DEFAULT_GLM_DISPERSION_CONFIDENCE,
        max_se: DEFAULT_GLM_MAX_SE,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    }
}

/// `n` rows: two standard normal features of slopes 0.3 and −0.2, the
/// log-level moving linearly by `drift` over the rows (from −0.5 rising,
/// from 1 falling, 0.2 level); the family's draw at the mean.
fn drifting(c: &GlmCfg, n: usize, drift: f64, seed: u64) -> Vec<(Vec<f64>, f64)> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x0871;
    let from = if drift > 0.0 {
        -0.5
    } else if drift < 0.0 {
        1.0
    } else {
        0.2
    };
    (0..n)
        .map(|i| {
            let x = vec![normal(&mut s), normal(&mut s)];
            let level = from + drift * i as f64 / (n - 1) as f64;
            let mu = (level + 0.3 * x[0] - 0.2 * x[1]).exp();
            let y = match c.family {
                GlmFamily::Poisson => poisson_draw(&mut s, mu),
                _ => tweedie_draw(&mut s, mu, c.var_power),
            };
            (x, y)
        })
        .collect()
}

/// The decayed maximum of every row, `λ^age` at the last row's age, by
/// Newton on the oracle's LU, and its standard errors (the Pearson
/// dispersion for the Tweedie).
fn decayed_maximum(c: &GlmCfg, rows: &[(Vec<f64>, f64)], half_life: f64) -> (Vec<f64>, Vec<f64>) {
    let n = rows.len();
    let (mut buf, mut sv, mut svy) = (Vec::new(), 0.0, 0.0);
    for (i, (x, y)) in rows.iter().enumerate() {
        let v = (-((n - 1 - i) as f64 / half_life)).exp2();
        buf.extend_from_slice(x);
        buf.push(*y);
        buf.push(v);
        sv += v;
        svy += v * y;
    }
    let fam = c.family();
    let flat = GlmCfg {
        ridge: 1e-300,
        ..c.clone()
    };
    let mut start = vec![0.0; NF + 1];
    start[0] = fam.start_eta(svy / sv);
    let b = super::review_tests::batch(&flat, &buf, &start);
    let k = NF + 1;
    let (mut info, mut pearson) = (vec![0.0; k * k], 0.0);
    for row in buf.as_chunks::<{ NF + 2 }>().0 {
        let xt = [1.0, row[0], row[1]];
        let wk = fam.working(dot_aug(&b, &row[..NF], true), row[NF]).unwrap();
        let v = row[NF + 1];
        for i in 0..k {
            for j in 0..k {
                info[i * k + j] += v * wk.w * xt[i] * xt[j];
            }
        }
        pearson += v * (row[NF] - wk.mu).powi(2) / fam.variance(wk.mu);
    }
    let phi = match c.family {
        GlmFamily::Tweedie => pearson / (sv - k as f64),
        _ => 1.0,
    };
    let inv = oracle::inverse(&info);
    (b, (0..k).map(|i| (phi * inv[i * k + i]).sqrt()).collect())
}

/// The fit after every row against the decayed maximum, in its standard
/// errors: the largest coefficient's gap.
fn gap(c: &GlmCfg, half_life: f64, drift: f64, seed: u64, frozen: bool) -> f64 {
    let rows = drifting(c, 6000, drift, seed);
    let mut m = Glm::new(c.clone()).unwrap();
    m.work.frozen_curvature = frozen;
    for (i, (x, y)) in rows.iter().enumerate() {
        m.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let (want, se) = decayed_maximum(c, &rows, half_life);
    m.coefficients()[0]
        .iter()
        .zip(&want)
        .zip(&se)
        .map(|((a, w), s)| (a - w).abs() / s)
        .fold(0.0, f64::max)
}

/// **The Poisson's corner is the data's.** For the Poisson `σ (λG₀₀ + w μ)
/// = λG₀₀ + w y` on every learned row, so from the refit's commit on `G₀₀`
/// less the decayed sum of the targets, `Σ λ^age w y`, only decays: within
/// 1e-12 of the sum over 3,000 rows of a drifting level, features and all.
/// Frozen, the corner is the rows' means at the fits that scored them, and
/// the difference moves by more than 1e-3 of the sum. Under the Tweedie,
/// whose corner is no sum of the data's, the identity is not held.
#[test]
fn the_poissons_corner_is_the_decayed_sum_of_its_targets() {
    for frozen in [false, true] {
        let c = spec(GlmFamily::Poisson, 1.0, 200.0);
        let rows = drifting(&c, 3000, 1.5, 7);
        let mut m = Glm::new(c.clone()).unwrap();
        m.work.frozen_curvature = frozen;
        let lam = c.decay.factor(1.0);
        let (mut sum, mut at_commit, mut worst) = (0.0f64, None::<(f64, f64)>, 0.0f64);
        for (i, (x, y)) in rows.iter().enumerate() {
            m.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            sum = if i == 0 { *y } else { lam * sum + y };
            if m.refit_status()[0].done {
                let (r0, decayed) = at_commit.get_or_insert((m.gram[0][0] - sum, 1.0));
                let want = *r0 * *decayed;
                worst = worst.max((m.gram[0][0] - sum - want).abs() / sum);
                *decayed *= lam;
            }
        }
        assert!(at_commit.is_some(), "the refit committed");
        if frozen {
            assert!(worst > 1e-3, "frozen {worst}");
        } else {
            assert!(worst < 1e-12, "re-read {worst}");
        }
    }
}

/// A Poisson log-level rising, falling and level by 1.5 over 6,000 rows,
/// half-life 1,500: the one-pass fit within 0.5 of the decayed maximum's
/// standard errors in every coefficient. Over 8 seeds re-read 0.12, 0.11
/// and 0.01 on average (at most 0.21); frozen 5.0, 4.3 and 0.01 (at most
/// 5.4).
#[test]
fn the_one_pass_fit_follows_the_decayed_maximum_under_drift() {
    let c = spec(GlmFamily::Poisson, 1.0, 1500.0);
    for drift in [1.5, -1.5, 0.0] {
        let reread = gap(&c, 1500.0, drift, 1, false);
        assert!(reread < 0.5, "drift {drift}: re-read {reread}");
        if drift != 0.0 {
            let frozen = gap(&c, 1500.0, drift, 1, true);
            assert!(frozen > 3.0, "drift {drift}: frozen {frozen}");
        }
    }
}

/// The same at half-lives of 500, 1,500 and 5,000 rows, two seeds, the
/// Poisson and the Tweedie at `p = 1.5`, within 0.75. Over 8 seeds the
/// re-read's largest was 0.60 (the Poisson at 5,000 rows, where the
/// maximum's standard error is 0.011 and its gap 0.003 in `η`: the slopes'
/// moves, which the re-read takes to first order), against 9.2 frozen.
#[test]
#[ignore = "extended: 36 streams of 6,000 rows and their batch fits"]
fn the_one_pass_fit_follows_the_decayed_maximum_at_every_memory() {
    for (family, p) in [(GlmFamily::Poisson, 1.0), (GlmFamily::Tweedie, 1.5)] {
        for half_life in [500.0, 1500.0, 5000.0] {
            let c = spec(family, p, half_life);
            for drift in [1.5, -1.5, 0.0] {
                for seed in 2..4 {
                    let g = gap(&c, half_life, drift, seed, false);
                    assert!(
                        g < 0.75,
                        "{family:?} H {half_life} drift {drift} seed {seed}: {g}"
                    );
                }
            }
        }
    }
}

/// A state saved at any row of a re-reading stream continues as the one
/// that was not saved, to the bit, its standard error of `η` included:
/// the row's solve is of the state's own `G + P`, so the factor the next
/// row's gate reads is the one a loaded state forms. Failed with the
/// factor of `G' + P/σ` scaled by `√σ` kept instead (1 to 2 ulps of the
/// standard error on the first row after each load).
#[test]
fn a_saved_state_continues_the_reread_to_the_bit() {
    for (family, power) in [(GlmFamily::Poisson, 1.0), (GlmFamily::Tweedie, 1.5)] {
        let c = GlmCfg {
            emit_se_eta: true,
            ..spec(family, power, 200.0)
        };
        let rows = drifting(&c, 3000, 1.5, 7);
        let mut probe = Glm::new(c.clone()).unwrap();
        let on = rows
            .iter()
            .position(|(x, y)| {
                probe.step(x, &[Some(*y)], 1.0, 1.0);
                probe.rereads(0).is_some()
            })
            .expect("the start ends")
            + 1;
        assert!(on + 300 < rows.len(), "{family:?}: the start ends at {on}");
        for at in [on, on + 37, on + 300] {
            let mut a = Glm::new(c.clone()).unwrap();
            for (x, y) in &rows[..at] {
                a.step(x, &[Some(*y)], 1.0, 1.0);
            }
            assert!(
                a.rereads(0).is_some(),
                "{family:?}: the re-read is on at {at}"
            );
            let saved = rmp_serde::to_vec_named(&a.state()).unwrap();
            let mut b = Glm::restore(&rmp_serde::from_slice(&saved).unwrap()).unwrap();
            for (i, (x, y)) in rows[at..].iter().enumerate() {
                let (p, q) = (
                    a.step(x, &[Some(*y)], 1.0, 1.0),
                    b.step(x, &[Some(*y)], 1.0, 1.0),
                );
                assert_eq!(
                    p.pred[0].to_bits(),
                    q.pred[0].to_bits(),
                    "{family:?} at {at}+{i}"
                );
                let (Some(crate::Extra::Glm { se_eta: u }), Some(crate::Extra::Glm { se_eta: v })) =
                    (&p.extra, &q.extra)
                else {
                    panic!("expected se_eta");
                };
                let bits = |s: &[f64]| s.iter().map(|e| e.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(u), bits(v), "{family:?} at {at}+{i}: se_eta");
            }
            assert_eq!(a.beta, b.beta);
        }
    }
}
