//! What `bocpd`'s settings, caps and accessors do, each at both sides of its
//! threshold.

use super::tests::{Normals, cfg};
use super::*;
use crate::OnlineModel;

fn extras(c: BocpdCfg, e: BocpdCfgExtras) -> BocpdCfg {
    BocpdCfg {
        extras: Some(Box::new(e)),
        ..c
    }
}

fn known(d: usize, obs_var: &[f64]) -> BocpdCfg {
    extras(
        BocpdCfg {
            emission: BocpdEmission::KnownVariance,
            prior_nu: None,
            prior_scale: None,
            prior_kappa: 0.25,
            ..cfg(d)
        },
        BocpdCfgExtras {
            obs_var: Some(obs_var.to_vec()),
            ..Default::default()
        },
    )
}

/// [`known`] with its `τ²` given, so no row is held to set it.
fn known_at(d: usize, obs_var: &[f64], tau2: f64) -> BocpdCfg {
    BocpdCfg {
        prior_scale: Some(vec![tau2]),
        ..known(d, obs_var)
    }
}

fn capped(c: BocpdCfg, bytes: u64) -> BocpdCfg {
    let e = c.extras.as_deref().cloned().unwrap_or_default();
    extras(
        c,
        BocpdCfgExtras {
            max_state_bytes: Some(bytes),
            ..e
        },
    )
}

/// A run reset in another run's buffers is the run made afresh, whichever
/// buffer had another length.
#[test]
fn a_reset_run_is_a_new_run_whatever_its_buffers_held() {
    for wrong in 0..4 {
        let mut run = Run::new_for(3, BocpdEmission::Gaussian, true);
        run.len = 5.0;
        run.n = 2.5;
        for v in [
            &mut run.mean,
            &mut run.m2,
            &mut run.mean_lo,
            &mut run.prior_mean,
        ] {
            v.fill(7.0);
        }
        let v = [
            &mut run.mean,
            &mut run.m2,
            &mut run.mean_lo,
            &mut run.prior_mean,
        ];
        v.into_iter().nth(wrong).unwrap().push(7.0);
        run.reset_for(3, BocpdEmission::Gaussian, true);
        assert_eq!(
            run,
            Run::new_for(3, BocpdEmission::Gaussian, true),
            "buffer {wrong}"
        );
    }
}

/// Under a known variance with no prior scale, `Ψ₀` is `diag(s²/κ₀)`.
#[test]
fn a_known_variance_gives_the_prior_variance_of_a_regimes_mean() {
    for (obs, want) in [
        (vec![1.0, 9.0], [4.0, 0.0, 0.0, 36.0]),
        (vec![2.0], [8.0, 0.0, 0.0, 8.0]),
    ] {
        let mut m = Bocpd::new(known(2, &obs)).unwrap();
        for row in 0..20 {
            m.step(&[0.1 * f64::from(row), 1.0], &[], 1.0, 1.0);
        }
        assert_eq!(m.prior().unwrap().1, want);
    }
}

/// No row is reported until the rows before it weigh `min_weight`.
#[test]
fn outputs_are_withheld_below_min_weight() {
    for c in [cfg(1), known_at(1, &[1.0], 4.0)] {
        let mut m = Bocpd::new(BocpdCfg {
            min_weight: 4.0,
            ..c
        })
        .unwrap();
        for row in 0..8 {
            let pred = m.step(&[0.1 * row as f64], &[], 1.0, 1.0).pred;
            assert_eq!(pred.iter().all(|v| v.is_nan()), row < 4, "row {row}");
            assert_eq!(pred.iter().all(|v| v.is_finite()), row >= 4, "row {row}");
        }
    }
}

/// With Kish's sums on, a row's size is `(Σw)²/Σw²` of the rows before it.
#[test]
fn the_kish_size_of_the_rows_is_kept_where_asked() {
    let mut m = Bocpd::new(cfg(1)).unwrap();
    let mut out = vec![9.0];
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut out));
    assert!(out.is_empty());
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    let weights = [1.0, 3.0, 0.5];
    for w in weights {
        m.step(&[0.2], &[], 1.0, w);
    }
    assert!(m.target_kish_into(&mut out));
    let sum: f64 = weights.iter().sum();
    let squares: f64 = weights.iter().map(|w| w * w).sum();
    assert!((out[0] - sum * sum / squares).abs() < 1e-12, "{out:?}");
    m.set_min_weight_kish(false);
    assert!(!m.target_kish_into(&mut out));
}

/// Extras that are all defaults are no extras, and are not saved.
#[test]
fn default_extras_leave_the_saved_config_as_it_was() {
    let plain = cfg(2);
    let empty = extras(cfg(2), BocpdCfgExtras::default());
    assert!(BocpdCfgExtras::default().is_empty());
    assert_eq!(
        rmp_serde::to_vec_named(&plain).unwrap(),
        rmp_serde::to_vec_named(&empty).unwrap()
    );
}

/// The cap must hold two runs: the empty one and one with rows. A run is
/// `3 + 2d` words under a known variance, `3 + 3d` under `diag` and
/// `3 + 2d + d²` under `gaussian`, of 8 bytes each.
#[test]
fn a_cap_must_hold_two_live_runs() {
    let gaussian = BocpdCfg {
        emission: BocpdEmission::Gaussian,
        prior_nu: Some(6.0),
        ..cfg(3)
    };
    for (c, words) in [(known(3, &[1.0]), 9), (cfg(3), 12), (gaussian, 18)] {
        let two = 2 * 8 * words;
        let at = Bocpd::new(capped(c.clone(), two));
        assert!(at.is_ok(), "{words}: {:?}", at.err());
        let err = Bocpd::new(capped(c.clone(), two - 1)).unwrap_err();
        assert!(err.contains("two at least"), "{err}");
    }
}

/// A known variance is positive, one per feature or one for all, and goes
/// with no other emission.
#[test]
fn a_known_variance_is_refused_where_it_does_not_apply() {
    let refused = |c: BocpdCfg, what: &str| {
        let err = Bocpd::new(c).unwrap_err();
        assert!(err.contains(what), "{err}");
    };
    refused(known(2, &[1.0, 0.0]), "finite and above 0");
    refused(
        BocpdCfg {
            robust_beta: 0.1,
            ..known(1, &[1.0])
        },
        "robust_beta cannot be used with obs_var",
    );
    refused(
        BocpdCfg {
            emission: BocpdEmission::Diag,
            ..known(1, &[1.0])
        },
        "applies only under known-variance",
    );
}

/// Past the cap the runs of least mass go, never the empty one, and the rest
/// keep their order.
#[test]
fn a_cap_keeps_the_empty_run_and_the_heaviest_others() {
    for n in [2usize, 3, 9, 40, 90] {
        let mut m = Bocpd::new(capped(cfg(1), 48 * n as u64)).unwrap();
        let total = 200;
        m.runs = (0..total)
            .map(|i| {
                let mut r = Run::new_for(1, BocpdEmission::Diag, false);
                r.len = i as f64;
                r
            })
            .collect();
        // Distinct masses in no order, the empty run's the least.
        m.logjoint = (0..total)
            .map(|i| {
                if i == 0 {
                    -500.0
                } else {
                    -(((i * 7919) % 211) as f64)
                }
            })
            .collect();
        let mut heaviest: Vec<usize> = (1..total).collect();
        heaviest.sort_by(|&a, &b| m.logjoint[b].total_cmp(&m.logjoint[a]));
        let mut want: Vec<usize> = heaviest[..n - 1].to_vec();
        want.push(0);
        want.sort_unstable();
        let joint: Vec<f64> = want.iter().map(|&i| m.logjoint[i]).collect();
        m.cap_runs();
        let kept: Vec<usize> = m.runs.iter().map(|r| r.len as usize).collect();
        assert_eq!(kept, want, "cap {n}");
        assert_eq!(m.logjoint, joint, "cap {n}");
    }
}

/// `NegBinomial(1, p)` segment lengths are geometric, so the run-length
/// hazard is the constant `p`: the log joint is the constant hazard's.
#[test]
fn a_geometric_run_length_hazard_is_the_constant_one() {
    let p = 0.02;
    for c in [cfg(2), known_at(2, &[1.0, 4.0], 4.0)] {
        let mut constant = Bocpd::new(BocpdCfg {
            hazard: 1.0 / p,
            ..c.clone()
        })
        .unwrap();
        let e = c.extras.as_deref().cloned().unwrap_or_default();
        let mut table = Bocpd::new(extras(
            BocpdCfg {
                hazard: 1.0 / p,
                ..c
            },
            BocpdCfgExtras {
                nb_hazard: Some((1, p)),
                ..e
            },
        ))
        .unwrap();
        let mut g = Normals::new(5);
        for row in 0..80 {
            let x = [g.normal(), 3.0 + g.normal()];
            let w = [1.0, 0.25, 2.0][row % 3];
            let a = constant.step(&x, &[], 1.0, w).pred;
            let b = table.step(&x, &[], 1.0, w).pred;
            for (u, v) in a.iter().zip(&b) {
                assert!((u - v).abs() <= 1e-10 * u.abs().max(1.0), "row {row}");
            }
            assert_eq!(constant.logjoint.len(), table.logjoint.len());
            for (u, v) in constant.logjoint.iter().zip(&table.logjoint) {
                assert!(
                    (u - v).abs() <= 1e-10 * u.abs().max(1.0),
                    "row {row}: {u} {v}"
                );
            }
        }
    }
}

/// Under a known variance the run lengths reported are the most probable
/// run's (the shortest of equals) and the posterior's mean.
#[test]
fn a_known_variance_reports_the_run_lengths_of_its_posterior() {
    let mut m = Bocpd::new(known_at(1, &[1.0], 4.0)).unwrap();
    let mut g = Normals::new(31);
    for row in 0..150 {
        let level = if row < 90 { 0.0 } else { 8.0 };
        let x = [level + g.normal()];
        let post = m.run_posterior();
        let lens: Vec<f64> = m.runs.iter().map(|r| r.len).collect();
        let pred = m.step(&x, &[], 1.0, 1.0).pred;
        let mode = (0..post.len()).fold(0, |b, i| if post[i] > post[b] { i } else { b });
        let mean: f64 = post.iter().zip(&lens).map(|(p, l)| p * l).sum();
        assert_eq!(pred[1], lens[mode], "row {row}");
        assert!(
            (pred[2] - mean).abs() <= 1e-9 * mean.max(1.0),
            "row {row}: {} vs {mean}",
            pred[2]
        );
    }
    // Two runs of equal mass, above the empty run's: the shorter is named.
    m.logjoint.iter_mut().for_each(|l| *l = -50.0);
    m.logjoint[2] = -1.0;
    m.logjoint[4] = -1.0;
    m.joint_z.0 = None;
    let want = m.runs[2].len;
    assert!(want < m.runs[4].len);
    assert_eq!(m.predict(&[0.0], 1.0).pred[1], want);
}

/// Under a known variance a weighted row's likelihood is raised to its share
/// of the mean weight, `π(x)^{w/w̄}`, and it counts as that many rows of a
/// run.
#[test]
fn a_known_variance_weighs_a_row_by_its_share_of_the_mean_weight() {
    let (s2, tau2, h) = (2.0, 8.0, 0.01);
    let mut m = Bocpd::new(known_at(1, &[s2], tau2)).unwrap();
    // One run's rows as (x, share of the mean weight), and its log joint.
    let mut runs: Vec<Vec<(f64, f64)>> = vec![vec![]];
    let mut joint = vec![0.0f64];
    let mut seen = Vec::new();
    let mut g = Normals::new(71);
    for row in 0..40 {
        let x = g.normal() + if row < 20 { 0.0 } else { 4.0 };
        let w = 0.5 + ((row * 3) % 5) as f64;
        m.step(&[x], &[], 1.0, w);
        seen.push(w);
        let rel = w / (seen.iter().sum::<f64>() / seen.len() as f64);
        let grown: Vec<f64> = runs
            .iter()
            .zip(&joint)
            .map(|(rows, j)| {
                let n: f64 = rows.iter().map(|r| r.1).sum();
                let mean = if n > 0.0 {
                    rows.iter().map(|r| r.0 * r.1).sum::<f64>() / n
                } else {
                    0.0
                };
                // The regime mean's posterior is `N(nτ²x̄/(s² + nτ²),
                // τ²s²/(s² + nτ²))`; the row adds `s²` to its variance.
                let at = n * tau2 * mean / (s2 + n * tau2);
                let var = tau2 * s2 / (s2 + n * tau2) + s2;
                let lp = -0.5 * ((std::f64::consts::TAU * var).ln() + (x - at).powi(2) / var);
                j + rel * lp
            })
            .collect();
        let top = grown.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mass: f64 = grown.iter().map(|l| (l - top).exp()).sum();
        joint = std::iter::once(top + mass.ln() + f64::ln(h))
            .chain(grown.iter().map(|l| l + f64::ln_1p(-h)))
            .collect();
        for rows in &mut runs {
            rows.push((x, rel));
        }
        runs.insert(0, vec![]);
        assert_eq!(m.logjoint.len(), joint.len(), "row {row}");
        for (i, (got, want)) in m.logjoint.iter().zip(&joint).enumerate() {
            assert!(
                (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                "row {row} run {i}: {got} vs {want}"
            );
        }
    }
}

/// A predictive whose log density is not a number is none at all.
#[test]
fn a_row_too_far_to_score_has_no_predictive() {
    let m = Bocpd::new(known(1, &[1.0])).unwrap();
    let run = Run::new_for(1, BocpdEmission::KnownVariance, false);
    assert!(
        m.log_predictive_known_var(&run, &[1.0], &[0.0], &[1.0])
            .is_some()
    );
    // `diff²` overflows, and the log density is `−∞`.
    assert!(
        m.log_predictive_known_var(&run, &[1e200], &[0.0], &[1.0])
            .is_none()
    );
}

/// A warm-up over a span holds `8(d + 4)` bytes a row, and says so; no other
/// state is held to a cap.
#[test]
fn a_warm_up_over_a_span_reports_the_bytes_it_holds() {
    let warm = |warm_clock: Option<f64>| {
        Bocpd::new(capped(
            BocpdCfg {
                prior_mean: None,
                prior_scale: None,
                warm_rows: warm_clock.is_none().then_some(6),
                warm_clock,
                ..cfg(3)
            },
            10_000,
        ))
        .unwrap()
    };
    let mut span = warm(Some(100.0));
    let mut rows = warm(None);
    for held in 0..4u64 {
        assert_eq!(span.held_state(), Some((held * 56, 10_000)));
        assert_eq!(span.state_row_bytes(), Some(56));
        assert_eq!(rows.held_state(), None);
        assert_eq!(rows.state_row_bytes(), None);
        span.step(&[1.0, 2.0, 3.0], &[], 1.0, 1.0);
        rows.step(&[1.0, 2.0, 3.0], &[], 1.0, 1.0);
    }
    let done = Bocpd::new(cfg(3)).unwrap();
    assert_eq!(done.held_state(), None);
    assert_eq!(done.state_row_bytes(), None);
}

/// A state is refused where its live runs pass the cap, where the cap it
/// passed by is not above the cap it is held to, or where it holds a
/// span's first clock with no span.
#[test]
fn a_state_no_stream_writes_is_refused_on_load() {
    let mut m = Bocpd::new(cfg(1)).unwrap();
    for row in 0..20 {
        m.step(&[row as f64 * 0.1], &[], 1.0, 1.0);
    }
    let bytes = m.run_bytes(m.runs.len());
    assert_eq!(bytes, 48 * m.runs.len() as u64);
    for (cap, ok) in [(bytes + 8, true), (bytes, true), (bytes - 1, false)] {
        m.set_state_cap(Some(cap));
        assert_eq!(m.check_loaded().is_ok(), ok, "cap {cap} of {bytes}");
    }
    m.set_state_cap(None);
    assert!(m.check_loaded().is_ok());

    let cap = m.active_cap();
    for (over, ok) in [(cap + 1, true), (cap, false), (cap - 1, false)] {
        let mut s = m.clone();
        s.over = Some(over);
        assert_eq!(s.check_loaded().is_ok(), ok, "over {over} of {cap}");
    }

    let mut s = m.clone();
    s.warm_first = Some(crate::Stamp::Int(1, 0.0));
    assert!(s.check_loaded().is_err());
}

/// Where the rows set the prior's scale, they are held until the scale's
/// relative standard error `√(2/(n−1))` is a half: nine rows of one weight,
/// or more where the weights differ and Kish's size is less than the count.
#[test]
fn rows_are_held_until_the_scale_is_set_to_a_half() {
    let held = |weights: &[f64]| {
        let mut m = Bocpd::new(BocpdCfg {
            prior_mean: None,
            prior_scale: None,
            prior_nu: None,
            ..cfg(1)
        })
        .unwrap();
        let mut g = Normals::new(9);
        for (row, &w) in weights.iter().enumerate() {
            assert!(m.warming(), "settled at row {row}");
            m.step(&[g.normal()], &[], 1.0, w);
        }
        m.warming()
    };
    assert!(held(&[1.0; 8]));
    assert!(!held(&[1.0; 9]));
    // One row of weight 10 among unit ones: after eleven rows
    // `n_kish = 400/110 < 9`.
    let mut uneven = [1.0; 11];
    uneven[0] = 10.0;
    assert!(held(&uneven));
}
