//! Behaviour at the edges of `ewridge`'s prior and late-row paths: what a
//! disarmed per-row prior reaches, which targets may share one prior system,
//! what a row learned late adds to a window, and which saved states load.

use super::*;
use crate::{OnlineModel, Stamp};

/// A prior config: `K = 3` coefficients (an intercept and two features).
fn cfg(n_targets: usize) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 2,
        n_targets,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![0.25],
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
        prior_weight: Some(5.0),
        prior_include_intercept: true,
    }
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn bytes(m: &EwRidge) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

/// Armed per-row priors reach the one row they were armed for, and none once
/// disarmed: by `clear_step_priors`, by arming with neither slice, by a row
/// the model refuses, or by a row of weight 0. After any of them the next row
/// reads no cold-start prior (no prediction) and commits no prior.
#[test]
fn disarmed_per_row_priors_reach_no_later_row() {
    let bp = [2.0, 0.5, -1.0];
    let x = [1.0, 2.0];
    type Disarm = (&'static str, fn(&mut EwRidge));
    let ways: [Disarm; 4] = [
        ("cleared", |m| m.clear_step_priors()),
        ("armed with nothing", |m| m.set_step_priors_flat(None, None)),
        ("spent on a refused row", |m| {
            m.step(&[f64::NAN, 0.0], &[Some(1.0)], 1.0, 1.0);
        }),
        ("spent on a weightless row", |m| {
            m.step(&[1.0, 2.0], &[Some(1.0)], 1.0, 0.0);
        }),
    ];
    for (how, disarm) in ways {
        let mut m = EwRidge::new(cfg(1)).unwrap();
        m.set_step_priors_flat(Some(&bp), Some(&bp));
        disarm(&mut m);
        assert!(m.dynamic_prior().is_none(), "{how}");
        let step = m.step(&x, &[Some(1.0)], 1.0, 1.0);
        assert!(step.pred[0].is_nan(), "{how}: {}", step.pred[0]);
        assert!(m.dynamic_prior().is_none(), "{how}");
    }
    // Armed and left alone, the row does read them.
    let mut m = EwRidge::new(cfg(1)).unwrap();
    m.set_step_priors_flat(Some(&bp), Some(&bp));
    let step = m.step(&x, &[Some(1.0)], 1.0, 1.0);
    assert!((step.pred[0] - (2.0 + 0.5 - 2.0)).abs() < 1e-12);
    assert!(m.dynamic_prior().is_some());
}

/// A late row's age on a refused row does not reach the next one.
#[test]
fn a_late_rows_age_dies_with_a_refused_row() {
    let c = cfg(1);
    let (mut held, mut plain) = (EwRidge::new(c.clone()).unwrap(), EwRidge::new(c).unwrap());
    for m in [&mut held, &mut plain] {
        m.step(&[0.5, -0.5], &[Some(1.0)], 1.0, 3.0);
    }
    held.hold_row_age(0.5, 1.0);
    for m in [&mut held, &mut plain] {
        m.step(&[f64::NAN, 0.0], &[Some(1.0)], 1.0, 3.0);
        m.step(&[1.0, 0.25], &[Some(2.0)], 1.0, 7.0);
    }
    assert_eq!(bytes(&held), bytes(&plain));
}

/// An age is the decay a late row has taken, above 0 and under 1. One outside
/// that range is a row in its place, on a model that reads the rows' mean
/// weight either way (`prior_weight` or `ridge_scale`).
#[test]
fn an_age_outside_zero_to_one_is_a_row_in_its_place() {
    let mut scaled = cfg(1);
    scaled.prior_weight = None;
    scaled.ridge_scale = true;
    for c in [cfg(1), scaled] {
        for bad in [0.0, -0.5, 1.5, 2.0, f64::INFINITY, f64::NAN] {
            let (mut held, mut plain) = (
                EwRidge::new(c.clone()).unwrap(),
                EwRidge::new(c.clone()).unwrap(),
            );
            for (i, w) in [3.0, 5.0, 0.25].into_iter().enumerate() {
                let x = [i as f64, 1.0 - 0.5 * i as f64];
                held.hold_row_age(bad, 1.0);
                held.step(&x, &[Some(1.0 + i as f64)], 1.0, w);
                plain.step(&x, &[Some(1.0 + i as f64)], 1.0, w);
                assert_eq!(
                    bytes(&held),
                    bytes(&plain),
                    "ridge_scale {}, age {bad}, row {i}",
                    c.ridge_scale
                );
            }
        }
    }
}

/// Under the output-only floor, a model that judges each row by its own
/// leverage (the identification rule) or starts from a prior has a floor of
/// its own of 0: `min_weight` withholds the output alone, and the residual
/// variance and every coefficient are the ones the model with no `min_weight`
/// keeps, from the first row.
#[test]
fn a_prior_or_the_identification_rule_needs_no_weight_of_its_own() {
    for identify in [true, false] {
        let c = |min_weight: f64| {
            let mut c = cfg(1);
            c.decay = Decay::Halflife(30.0);
            c.ridge = vec![1e-6];
            c.min_weight = min_weight;
            c.solve_every = 1e9;
            c.max_rows_between_solves = u32::MAX;
            if identify {
                c.prior_weight = None;
            }
            c
        };
        let build = |min_weight: f64| {
            let mut m = EwRidge::new(c(min_weight)).unwrap();
            if identify {
                m.set_identify_limit(Some(std::f64::consts::SQRT_2));
            } else {
                m.set_dynamic_prior(Some(vec![vec![0.2, 0.6, -0.1]]))
                    .unwrap();
            }
            m.set_target_min_weight(vec![min_weight]).unwrap();
            m.set_min_weight_output_only(true);
            m
        };
        let (mut gated, mut free) = (build(10.0), build(0.0));
        let mut s = 7;
        for i in 0..40 {
            let x = [2.0 * lcg(&mut s) - 1.0, 2.0 * lcg(&mut s) - 1.0];
            let y = [Some(1.0 + x[0] - 0.5 * x[1] + lcg(&mut s))];
            let (a, b) = (gated.step(&x, &y, 1.0, 1.0), free.step(&x, &y, 1.0, 1.0));
            if a.pred[0].is_finite() {
                assert_eq!(
                    a.pred[0].to_bits(),
                    b.pred[0].to_bits(),
                    "identify {identify}, row {i}"
                );
            }
            assert_eq!(
                gated.sig2[0].to_bits(),
                free.sig2[0].to_bits(),
                "identify {identify}, row {i}: residual variance"
            );
            assert_eq!(gated.beta, free.beta, "identify {identify}, row {i}");
        }
        assert!(free.beta.is_some());
    }
}

/// One row: the features, the targets and the weight.
type Row = ([f64; 2], [Option<f64>; 2], f64);

/// Under `pairwise` gaps, targets on rows of their own that total the same
/// weight but differ in mean features, mean weight or total weight: target
/// `j` present when `i % every[j] == 0` at weight `w[j]`, its `x` shifted.
fn gapped_rows(n: usize, every: [usize; 2], w: [f64; 2]) -> Vec<Row> {
    let mut s = 3;
    (0..n)
        .map(|i| {
            let j = usize::from(i % every[0] != 0 && i % every[1] == 0);
            let there = i % every[j] == 0;
            let shift = if j == 0 { 0.0 } else { 2.0 };
            let x = [shift + lcg(&mut s), 2.0 * lcg(&mut s) - shift];
            let y = 0.5 + 1.5 * x[0] - 0.75 * x[1] + lcg(&mut s);
            let mut ys = [None, None];
            if there {
                ys[j] = Some(y);
            }
            (x, ys, w[j])
        })
        .collect()
}

fn pairwise_model(c: &EwRidgeCfg, priors: &[Vec<f64>]) -> EwRidge {
    let mut m = EwRidge::new(c.clone()).unwrap();
    m.set_dynamic_prior(Some(priors.to_vec())).unwrap();
    m
}

/// Each target's fit is its own, whatever else shares the model: under
/// `pairwise` gaps the Gram holds every row for every target, and two targets
/// share one prior system only where nothing in it differs (their weight,
/// their mean weight, and, beside an intercept, the features' mean over each
/// one's rows). Every case is held to a model of that target alone, fed every
/// row.
#[test]
fn each_targets_prior_fit_is_its_own() {
    let priors = [vec![0.2, 0.6, -0.1], vec![-0.4, 0.1, 0.9]];
    // (every, weights): equal total weight but different feature means;
    // different total weight; equal total weight but different mean weight.
    let cases = [
        ([2, 1], [1.0, 1.0]),
        ([1, 3], [1.0, 1.0]),
        ([3, 1], [2.0, 1.0]),
    ];
    for (every, w) in cases {
        for fit_intercept in [true, false] {
            let mut c = cfg(2);
            c.fit_intercept = fit_intercept;
            c.target_gaps = TargetGaps::Pairwise;
            let mut c1 = c.clone();
            c1.n_targets = 1;
            let k = c.k_total();
            let ps: Vec<Vec<f64>> = priors.iter().map(|p| p[..k].to_vec()).collect();
            let mut both = pairwise_model(&c, &ps);
            let mut alone = [pairwise_model(&c1, &ps[..1]), pairwise_model(&c1, &ps[1..])];
            for (i, (x, y, w)) in gapped_rows(60, every, w).iter().enumerate() {
                both.step(x, y, 1.0, *w);
                for (j, one) in alone.iter_mut().enumerate() {
                    one.step(x, &y[j..=j], 1.0, *w);
                    let got = &both.coefficients().unwrap()[j];
                    let want = &one.coefficients().unwrap()[0];
                    for (g, v) in got.iter().zip(want) {
                        assert!(
                            (g - v).abs() < 1e-9 || (g.is_nan() && v.is_nan()),
                            "every {every:?} w {w} intercept {fit_intercept} row {i} \
                             target {j}: {got:?} against {want:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Two targets whose systems are the same one are solved as one: without an
/// intercept the system holds no target mean, so equal weight and mean weight
/// is enough, whatever rows each target is on; beside an intercept the
/// feature means over each target's rows tell them apart, where those rows
/// differ.
#[test]
fn targets_whose_prior_system_is_the_same_share_it() {
    for (fit_intercept, rows_differ, shared) in [
        (false, true, true),
        (true, true, false),
        (true, false, true),
    ] {
        let mut c = cfg(2);
        c.fit_intercept = fit_intercept;
        c.target_gaps = TargetGaps::Pairwise;
        let k = c.k_total();
        let mut m = pairwise_model(&c, &[vec![0.1; k], vec![0.3; k]]);
        m.set_keep_factor(true);
        let mut s = 9;
        for i in 0..40 {
            let x = [
                lcg(&mut s) + if i % 2 == 0 { 0.0 } else { 3.0 },
                lcg(&mut s),
            ];
            let y = [Some(1.0 + x[0]), Some(2.0 - x[1])];
            let ys = if rows_differ {
                [y[0].filter(|_| i % 2 == 0), y[1].filter(|_| i % 2 == 1)]
            } else {
                y
            };
            m.step(&x, &ys, 1.0, 1.0);
        }
        let of = &m.ready.system_of;
        assert_eq!(
            of[0] == of[1],
            shared,
            "intercept {fit_intercept}, rows differ {rows_differ}: {of:?}"
        );
    }
}

/// A target with no rows is read from its prior alone. Where the prior pools
/// no intercept there is none to read, so it has no fit, whether or not a
/// `coef_prior` shrinks toward one; a target with rows beside it has one.
#[test]
fn a_target_with_no_rows_and_no_pooled_intercept_has_no_fit() {
    for coef_prior in [None, Some(vec![vec![0.0; 3]; 2])] {
        let mut c = cfg(2);
        c.prior_include_intercept = false;
        c.coef_prior = coef_prior.clone();
        let mut m = pairwise_model(&c, &[vec![0.2, 0.6, -0.1], vec![0.4, 0.1, 0.9]]);
        for (i, x) in [[1.0, 2.0], [0.5, -1.0], [-1.0, 0.25], [2.0, 1.0]]
            .iter()
            .enumerate()
        {
            m.step(x, &[Some(i as f64), None], 1.0, 1.0);
        }
        let beta = m.coefficients().unwrap();
        assert!(beta[0].iter().all(|v| v.is_finite()), "{beta:?}");
        assert!(
            beta[1].iter().all(|v| v.is_nan()),
            "{coef_prior:?}: {beta:?}"
        );
        assert!(
            m.predict(&[1.0, 1.0], 0.0).pred[1].is_nan(),
            "{coef_prior:?}"
        );
    }
}

/// A row learned several rows behind, inside a window: the prior is sized by
/// the decayed mean weight of the rows inside the window, each at its own
/// age, on every row as the late one passes through it.
#[test]
fn a_very_late_row_in_a_window_keeps_the_prior_its_size() {
    let half_life = 12.0;
    let len = 20.0;
    let mut c = cfg(1);
    c.decay = Decay::Halflife(half_life);
    c.ridge = vec![0.0];
    c.standardize = true;
    c.window = Some(len);
    let mut m = EwRidge::new(c.clone()).unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.2, 0.6, -0.1]]))
        .unwrap();
    let mut s = 8;
    // Every fifth row is held back and learned after the four that follow it.
    let mut order = Vec::new();
    for block in 0..16 {
        let at = 5 * block;
        order.extend([at + 1, at + 2, at + 3, at + 4, at]);
    }
    let mut newest = f64::NEG_INFINITY;
    let mut learned: Vec<(f64, f64)> = Vec::new();
    for (n, &r) in order.iter().enumerate() {
        let at = r as f64;
        let w = 0.2 + 3.0 * lcg(&mut s);
        let x = [2.0 * lcg(&mut s) - 1.0, 2.0 * lcg(&mut s) - 1.0];
        let y = [Some(x[0] - x[1] + lcg(&mut s))];
        m.stamp_next(Stamp::from(at));
        if at < newest {
            let age = c.decay.factor(newest - at);
            m.hold_row_age(age, newest - at);
            m.step(&x, &y, 0.0, w * age);
        } else {
            let d = if newest.is_finite() { at - newest } else { 0.0 };
            m.step(&x, &y, d, w);
            newest = at;
        }
        learned.push((at, w));
        m.settle(Stamp::from(newest + 1.0));
        let (mut num, mut den) = (0.0, 0.0);
        for &(t, w) in &learned {
            if newest + 1.0 - t < len {
                let share = 0.5f64.powf((newest - t) / half_life);
                num += share * w;
                den += share;
            }
        }
        let want = num / den;
        let got = m.prior_unit(0);
        assert!(
            (got - want).abs() < 1e-9 * want,
            "row {n} (at {at}): {got} against {want}"
        );
    }
}

/// A kept system states the prior weight it was solved with, above 0 and
/// finite, or nothing where that is `prior_weight` itself. A state with any
/// other weight is refused.
#[test]
fn a_saved_system_with_a_prior_weight_that_is_not_one_is_refused() {
    let mut m = EwRidge::new(cfg(1)).unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.2, 0.6, -0.1]]))
        .unwrap();
    m.set_keep_factor(true);
    let mut s = 11;
    for _ in 0..12 {
        let x = [lcg(&mut s), lcg(&mut s)];
        m.step(&x, &[Some(x[0] - x[1])], 1.0, 3.0);
    }
    assert!(
        m.ready
            .systems
            .iter()
            .flatten()
            .any(|sys| sys.prior_tau.is_some())
    );
    let restored = |tau: f64| {
        let mut st = m.state();
        let ModelState::EwRidge(inner) = &mut st.model else {
            unreachable!()
        };
        for sys in inner.ready.systems.vec_mut().iter_mut().flatten() {
            sys.prior_tau = Some(tau);
        }
        EwRidge::restore(&st)
    };
    assert!(restored(15.0).is_ok());
    assert!(restored(f64::MIN_POSITIVE).is_ok());
    for bad in [0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        match restored(bad) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{bad}: {e}"),
            other => panic!("{bad}: {other:?}"),
        }
    }
}

fn evidence_cfg(ridge: Vec<f64>) -> EwRidgeCfg {
    let mut c = cfg(3);
    c.prior_weight = None;
    c.evidence = Some(evidence::EvidenceCfg::default());
    c.ridge = ridge;
    c.feature_sets = vec![("ab".to_string(), vec![0, 1]), ("a".to_string(), vec![0])];
    c
}

/// `evidence` chooses the penalty from the data, so an explicit one is
/// refused: a nonzero one, and a grid of more than one entry whatever it
/// holds. No penalty, spelled `[0.0]`, is accepted.
#[test]
fn evidence_refuses_an_explicit_ridge_of_any_spelling_but_none() {
    assert!(evidence_cfg(vec![0.0]).validate().is_ok());
    for ridge in [vec![0.0, 0.0], vec![1.0], vec![0.0, 1.0]] {
        let e = evidence_cfg(ridge.clone()).validate().unwrap_err();
        assert!(e.contains("explicit ridge"), "{ridge:?}: {e}");
    }
}

/// Each slot's `evidence_alpha` and `evidence_lambda` are the noise and
/// weight precisions at MacKay's fixed point on its own columns and target:
/// with `w` the ridge fit at penalty `lambda / alpha` of the centred rows and
/// `gamma = p - (lambda / alpha) tr((X'X + lambda / alpha I)^-1)`,
/// `lambda |w|^2 = gamma` and `alpha |y - X w|^2 = n - 1 - gamma`. Slots are
/// `target * sets + set`.
#[test]
fn each_slots_evidence_precisions_are_its_own_fixed_point() {
    let n = 60;
    let mut m = EwRidge::new(evidence_cfg(vec![0.0])).unwrap();
    // Before the first solve every slot is NaN.
    for v in [m.evidence_alpha(), m.evidence_lambda()] {
        let v = v.unwrap();
        assert!(v.len() == 6 && v.iter().all(|x| x.is_nan()), "{v:?}");
    }
    let mut s = 5;
    let truth = [[2.0, -1.0, 0.1], [0.5, 3.0, 0.7], [-1.0, 0.25, 2.0]];
    let mut rows = Vec::new();
    for _ in 0..n {
        let x = [2.0 * lcg(&mut s) - 1.0, 2.0 * lcg(&mut s) - 1.0];
        let y: [f64; 3] = std::array::from_fn(|j| {
            let [a, b, noise] = truth[j];
            1.0 + a * x[0] + b * x[1] + noise * (lcg(&mut s) - 0.5)
        });
        m.step(&x, &y.map(Some), 1.0, 1.0);
        rows.push((x, y));
    }
    let (alpha, lambda) = (m.evidence_alpha().unwrap(), m.evidence_lambda().unwrap());
    assert_eq!((alpha.len(), lambda.len()), (6, 6));
    for j in 0..3 {
        for (c, set) in [vec![0usize, 1], vec![0]].iter().enumerate() {
            let slot = 2 * j + c;
            let (a, l) = (alpha[slot], lambda[slot]);
            assert!(a > 0.0 && l > 0.0, "slot {slot}: {a} {l}");
            let p = set.len();
            let mean_x: Vec<f64> = set
                .iter()
                .map(|&f| rows.iter().map(|r| r.0[f]).sum::<f64>() / n as f64)
                .collect();
            let mean_y = rows.iter().map(|r| r.1[j]).sum::<f64>() / n as f64;
            let xc: Vec<Vec<f64>> = rows
                .iter()
                .map(|r| (0..p).map(|i| r.0[set[i]] - mean_x[i]).collect())
                .collect();
            let yc: Vec<f64> = rows.iter().map(|r| r.1[j] - mean_y).collect();
            let mut g = vec![0.0; p * p];
            let mut b = vec![0.0; p];
            for (row, &t) in xc.iter().zip(&yc) {
                for i in 0..p {
                    b[i] += row[i] * t;
                    for k in 0..p {
                        g[i * p + k] += row[i] * row[k];
                    }
                }
            }
            let ratio = l / a;
            for i in 0..p {
                g[i * p + i] += ratio;
            }
            let w = crate::oracle::solve(&g, &b);
            let inv = crate::oracle::inverse(&g);
            let gamma = p as f64 - ratio * (0..p).map(|i| inv[i * p + i]).sum::<f64>();
            let sse: f64 = xc
                .iter()
                .zip(&yc)
                .map(|(row, &t)| (t - row.iter().zip(&w).map(|(x, w)| x * w).sum::<f64>()).powi(2))
                .sum();
            let size: f64 = w.iter().map(|v| v * v).sum();
            assert!(
                (l * size - gamma).abs() < 1e-7 * gamma,
                "slot {slot}: lambda |w|^2 {} against gamma {gamma}",
                l * size
            );
            let dof = n as f64 - 1.0 - gamma;
            assert!(
                (a * sse - dof).abs() < 1e-7 * dof,
                "slot {slot}: alpha sse {} against {dof}",
                a * sse
            );
        }
    }
}

/// A per-row prior armed on one side alone reaches its row: a `pre` prior is
/// read by that row's cold start and by no later one, and a `post` prior is
/// the model's own from after the row.
#[test]
fn a_prior_armed_before_or_after_a_row_alone_reaches_its_row() {
    let bp = [2.0, 0.5, -1.0];
    let x = [1.0, 2.0];
    let at_x = 2.0 + 0.5 - 2.0;

    // `pre`: the row reads it, and, learning no target, leaves no prior.
    let mut m = EwRidge::new(cfg(1)).unwrap();
    m.set_step_priors_flat(Some(&bp), None);
    let step = m.step(&x, &[None], 1.0, 1.0);
    assert!((step.pred[0] - at_x).abs() < 1e-12, "{}", step.pred[0]);
    assert!(m.dynamic_prior().is_none());
    let next = m.step(&x, &[Some(1.0)], 1.0, 1.0);
    assert!(next.pred[0].is_nan(), "{}", next.pred[0]);

    // `post`: the row reads no prior, and the next row reads it.
    let mut m = EwRidge::new(cfg(1)).unwrap();
    m.set_step_priors_flat(None, Some(&bp));
    let step = m.step(&x, &[None], 1.0, 1.0);
    assert!(step.pred[0].is_nan(), "{}", step.pred[0]);
    assert_eq!(m.dynamic_prior(), Some(&[bp.to_vec()][..]));
    let next = m.step(&x, &[Some(1.0)], 1.0, 1.0);
    assert!((next.pred[0] - at_x).abs() < 1e-12, "{}", next.pred[0]);
}

/// A row learned late in a window joins the residual variance at its own
/// weight: `sigma2` is the mean of the squared residuals of the rows inside
/// the window, each at its weight times the decay from its own stamp.
#[test]
fn a_late_rows_residual_joins_a_windows_variance_at_its_weight() {
    let half_life = 12.0;
    let len = 20.0;
    let mut c = cfg(1);
    c.prior_weight = None;
    c.decay = Decay::Halflife(half_life);
    c.ridge = vec![0.01];
    c.window = Some(len);
    let mut m = EwRidge::new(c).unwrap();
    let mut s = 8;
    let mut order = Vec::new();
    for block in 0..12 {
        let at = 5 * block;
        order.extend([at + 1, at + 2, at + 3, at + 4, at]);
    }
    let mut newest = f64::NEG_INFINITY;
    // (stamp, weight, squared residual) of each row that had a prediction.
    let mut learned: Vec<(f64, f64, f64)> = Vec::new();
    for (n, &r) in order.iter().enumerate() {
        let at = r as f64;
        let w = 0.2 + 3.0 * lcg(&mut s);
        let x = [2.0 * lcg(&mut s) - 1.0, 2.0 * lcg(&mut s) - 1.0];
        let y = 1.0 + x[0] - x[1] + lcg(&mut s);
        m.stamp_next(Stamp::from(at));
        let step = if at < newest {
            let age = 0.5f64.powf((newest - at) / half_life);
            m.hold_row_age(age, newest - at);
            m.step(&x, &[Some(y)], 0.0, w * age)
        } else {
            let d = if newest.is_finite() { at - newest } else { 0.0 };
            newest = at;
            m.step(&x, &[Some(y)], d, w)
        };
        if step.pred[0].is_finite() {
            learned.push((at, w, (y - step.pred[0]).powi(2)));
        }
        m.settle(Stamp::from(newest + 1.0));
        let (mut num, mut den) = (0.0, 0.0);
        for &(t, w, r2) in &learned {
            if newest + 1.0 - t < len {
                let share = w * 0.5f64.powf((newest - t) / half_life);
                num += share * r2;
                den += share;
            }
        }
        if den > 0.0 {
            let (want, got) = (num / den, m.sigma2()[0]);
            assert!(
                (got - want).abs() < 1e-8 * want,
                "row {n} (at {at}): {got} against {want}"
            );
        }
    }
}

/// With `min_weight` at 0 and no schedule due, a target's first row is its
/// own first solve: it has a fit from the next row, though the first row of
/// the model's was another target's.
#[test]
fn a_targets_first_row_is_solved_though_no_schedule_is_due() {
    let mut c = cfg(2);
    c.prior_weight = None;
    c.solve_every = 1e18;
    c.max_rows_between_solves = 1_000_000;
    let mut m = EwRidge::new(c).unwrap();
    for i in 0..4 {
        let x = [i as f64, 1.0 - i as f64 * 0.5];
        m.step(&x, &[Some(1.0 + i as f64), None], 1.0, 1.0);
    }
    m.step(&[1.0, 2.0], &[Some(0.5), Some(3.0)], 1.0, 1.0);
    let step = m.step(&[0.5, -1.0], &[Some(1.0), Some(1.0)], 1.0, 1.0);
    assert!(step.pred[1].is_finite(), "{:?}", step.pred);
}

/// A target that has a fit and whose weight has decayed below `min_weight`
/// crosses it again without a solve of its own: its own first solve is for a
/// target with no fit, whatever the other targets (here one with no row at
/// all, on two feature sets) hold.
#[test]
fn a_target_with_a_fit_that_crosses_its_floor_again_is_not_solved_by_its_own_right() {
    let mut c = cfg(2);
    c.prior_weight = None;
    c.decay = Decay::Halflife(1.0);
    c.min_weight = 3.0;
    c.feature_sets = vec![("ab".to_string(), vec![0, 1]), ("a".to_string(), vec![0])];
    c.solve_every = 1e18;
    c.max_rows_between_solves = 1_000_000;
    let mut m = EwRidge::new(c).unwrap();
    for i in 0..4 {
        let x = [i as f64, 1.0 - i as f64 * 0.5];
        m.step(&x, &[None, Some(1.0 + i as f64)], 0.0, 1.0);
    }
    let fit = m.beta.as_ref().unwrap()[2..4].to_vec();
    assert!(
        fit.iter().all(|s| s.iter().all(|v| v.is_finite())),
        "{fit:?}"
    );
    for i in 0..4 {
        m.step(&[i as f64, 0.5], &[None, None], 4.0, 1.0);
    }
    m.step(&[2.0, -3.0], &[None, Some(40.0)], 1.0, 5.0);
    assert_eq!(m.beta.as_ref().unwrap()[2..4].to_vec(), fit);
}

/// Relative ridge (each slope's penalty its own variance times `ridge`):
/// every target of a shared system gets its own solve, `w` with
/// `(C + ridge diag(C)) w = c_j` and `intercept = mean(y_j) - mean(x)' w`.
#[test]
fn every_target_of_a_relative_ridge_system_gets_its_own_coefficients() {
    let mut c = cfg(3);
    c.prior_weight = None;
    c.ridge = vec![0.5];
    let mut m = EwRidge::new(c).unwrap();
    m.set_ridge_relative(true).unwrap();
    let mut s = 31;
    let truth = [[1.0, 2.0, -1.0], [-2.0, 0.5, 3.0], [0.5, -3.0, 0.25]];
    let n = 25;
    let mut rows = Vec::new();
    for _ in 0..n {
        let x = [2.0 * lcg(&mut s) - 1.0, 10.0 * lcg(&mut s)];
        let y: [f64; 3] = std::array::from_fn(|j| {
            let [a, b, d] = truth[j];
            a + b * x[0] + d * x[1] + lcg(&mut s)
        });
        m.step(&x, &y.map(Some), 1.0, 1.0);
        rows.push((x, y));
    }
    let coef = m.coefficients().unwrap();
    let mean_x: [f64; 2] =
        std::array::from_fn(|i| rows.iter().map(|r| r.0[i]).sum::<f64>() / n as f64);
    for j in 0..3 {
        let mean_y = rows.iter().map(|r| r.1[j]).sum::<f64>() / n as f64;
        let mut g = vec![0.0; 4];
        let mut b = vec![0.0; 2];
        for (x, y) in &rows {
            for a in 0..2 {
                b[a] += (x[a] - mean_x[a]) * (y[j] - mean_y) / n as f64;
                for d in 0..2 {
                    g[a * 2 + d] += (x[a] - mean_x[a]) * (x[d] - mean_x[d]) / n as f64;
                }
            }
        }
        g[0] *= 1.5;
        g[3] *= 1.5;
        let w = crate::oracle::solve(&g, &b);
        let want = [mean_y - mean_x[0] * w[0] - mean_x[1] * w[1], w[0], w[1]];
        for (got, want) in coef[j].iter().zip(want) {
            assert!(
                (got - want).abs() < 1e-10,
                "target {j}: {:?} {want}",
                coef[j]
            );
        }
    }
}

/// A coefficient prior under a ridge of 0 has no weight: a target with no
/// row has no fit, as without the prior.
#[test]
fn a_prior_under_a_ridge_of_zero_gives_a_target_with_no_row_no_fit() {
    let mut c = cfg(2);
    c.prior_weight = None;
    c.ridge = vec![0.0];
    c.coef_prior = Some(vec![vec![1.0, 2.0, 3.0]; 2]);
    // One Gram for both targets, so the second's system is solved.
    c.target_gaps = TargetGaps::Pairwise;
    let mut m = EwRidge::new(c).unwrap();
    for i in 0..6 {
        let x = [i as f64, (i * i) as f64];
        m.step(&x, &[Some(1.0 + i as f64), None], 1.0, 1.0);
    }
    let step = m.step(&[1.0, 2.0], &[Some(1.0), None], 1.0, 1.0);
    assert!(
        step.pred[0].is_finite() && step.pred[1].is_nan(),
        "{:?}",
        step.pred
    );
    assert!(
        m.coefficients().unwrap()[1].iter().all(|v| v.is_nan()),
        "{:?}",
        m.coefficients()
    );
}

/// The identification rule folds a row's own `sqrt(1 + h(x))` into the
/// stream's statistic where the statistic passes and the row's is larger:
/// the gate's verdict is the larger of the two, and where the statistic
/// already reaches the limit it stands as it is.
#[test]
fn the_identification_gate_reads_the_larger_of_the_row_and_the_stream() {
    let mut c = cfg(2);
    c.prior_weight = None;
    c.ridge = vec![1e-6];
    let mut m = EwRidge::new(c).unwrap();
    m.set_identify_limit(Some(std::f64::consts::SQRT_2));
    let mut s = 12;
    for _ in 0..30 {
        let x = [lcg(&mut s) - 0.5, lcg(&mut s) - 0.5];
        // Target 1 has one row in three, so its statistic is larger.
        let y1 = (s % 3 == 0).then_some(x[1]);
        m.step(&x, &[Some(x[0]), y1], 1.0, 1.0);
    }
    let mut mean = Vec::new();
    assert!(m.error_inflation_into(&mut mean));
    assert!(mean.iter().all(|v| v.is_finite() && *v >= 1.0), "{mean:?}");
    let (mut below, mut above, mut over_mean, mut under_mean) = (false, false, false, false);
    for x in [[0.0, 0.0], [0.4, -0.4], [3.0, 0.0], [20.0, -15.0]] {
        let mut row = Vec::new();
        assert!(m.row_identification_into(&x, &mut row, f64::NEG_INFINITY));
        for limit in [1.0, mean[0] + 1e-3, 1e9] {
            let mut gate = Vec::new();
            assert!(m.error_inflation_gate_into(&x, 1.0, &mut gate, limit));
            for slot in 0..2 {
                let (mean, row, got) = (mean[slot], row[slot], gate[slot]);
                if mean >= limit {
                    above = true;
                    over_mean |= row > mean;
                    assert_eq!(got, mean, "x {x:?} limit {limit} slot {slot}");
                    continue;
                }
                below = true;
                under_mean |= row < mean;
                if row.max(mean) >= limit {
                    // The row's value by two routes (with and without the
                    // screen), to the rounding.
                    assert!(
                        (got - row).abs() < 1e-12 * row,
                        "x {x:?} limit {limit} slot {slot}: {got} against {row}"
                    );
                } else {
                    assert!(got < limit, "x {x:?} limit {limit} slot {slot}: {got}");
                }
            }
        }
    }
    assert!(below && above && over_mean && under_mean);
}

/// A gate at infinity withholds nothing, so no row is read into the
/// statistic: it is the one the model gives without the rule.
#[test]
fn an_infinite_gate_reads_no_row() {
    let mut c = cfg(1);
    c.prior_weight = None;
    c.ridge = vec![1e-6];
    let mut m = EwRidge::new(c).unwrap();
    m.set_identify_limit(Some(std::f64::consts::SQRT_2));
    let mut s = 12;
    for _ in 0..30 {
        let x = [lcg(&mut s) - 0.5, lcg(&mut s) - 0.5];
        m.step(&x, &[Some(x[0])], 1.0, 1.0);
    }
    let x = [20.0, -15.0];
    let mut without = m.clone();
    without.set_identify_limit(None);
    let (mut got, mut want) = (Vec::new(), Vec::new());
    assert!(m.error_inflation_gate_into(&x, 1.0, &mut got, f64::INFINITY));
    assert!(without.error_inflation_gate_into(&x, 1.0, &mut want, f64::INFINITY));
    assert_eq!(got, want);
}

/// Adopting the identification rule: a model that has one keeps its own, a
/// bounded fit takes none, and `min_weight` is taken from the spec only
/// where neither model holds it to the output.
#[test]
fn adopting_the_identification_rule_takes_only_what_is_missing() {
    let model = |min_weight: f64, output_only: bool, limit: Option<f64>| {
        let mut c = cfg(1);
        c.prior_weight = None;
        c.min_weight = min_weight;
        let mut m = EwRidge::new(c).unwrap();
        m.set_min_weight_output_only(output_only);
        m.set_identify_limit(limit);
        m
    };
    for (own, theirs, want) in [
        (true, false, 7.0),
        (false, true, 7.0),
        (true, true, 7.0),
        (false, false, 3.0),
    ] {
        let mut m = model(7.0, own, None);
        m.adopt_identification(&model(3.0, theirs, Some(2.0)));
        assert_eq!(m.identify_limit(), Some(2.0), "{own} {theirs}");
        assert_eq!(m.cfg.min_weight, want, "{own} {theirs}");
    }
    let mut has_one = model(7.0, false, Some(3.0));
    has_one.adopt_identification(&model(3.0, false, Some(2.0)));
    assert_eq!(
        (has_one.identify_limit(), has_one.cfg.min_weight),
        (Some(3.0), 7.0)
    );
    let mut c = cfg(1);
    c.prior_weight = None;
    c.constraint = Some(Constraint {
        lo: vec![0.0; 2],
        hi: vec![f64::INFINITY; 2],
        sum: None,
    });
    let mut bounded = EwRidge::new(c).unwrap();
    bounded.adopt_identification(&model(3.0, false, Some(2.0)));
    assert_eq!(bounded.identify_limit(), None);
}

/// Under a prior, a target with no weight and a prior reads an inflation of 1
/// (it adds no estimation variance of its own) in each of its slots; one with
/// no prior reads infinity.
#[test]
fn a_cold_targets_inflation_is_one_in_each_of_its_slots_with_a_prior_alone() {
    let mut c = cfg(2);
    c.ridge = vec![0.25, 1.0];
    let mut m = EwRidge::new(c).unwrap();
    let mut read = Vec::new();
    assert!(m.error_inflation_into(&mut read));
    assert!(read.iter().all(|v| v.is_infinite()), "{read:?}");
    m.set_dynamic_prior(Some(vec![vec![0.5, 1.0, -1.0]; 2]))
        .unwrap();
    assert!(m.error_inflation_into(&mut read));
    assert_eq!(read, [1.0; 4]);
    // Target 0 has rows and fits of its own, target 1 none.
    for i in 0..8 {
        let x = [(i % 3) as f64, (i % 4) as f64];
        m.step(&x, &[Some(1.0 + x[0]), None], 1.0, 1.0);
    }
    assert!(m.error_inflation_into(&mut read));
    assert_eq!(&read[2..], [1.0, 1.0], "{read:?}");
    assert!(
        read[..2].iter().all(|v| v.is_finite() && *v > 1.0),
        "{read:?}"
    );
}

/// The one to four slots of a row's predictions are written a slot at a time,
/// with no call of the C library's fill; a longer list (and every slot of it)
/// is filled.
#[test]
fn a_prediction_of_up_to_four_slots_is_cleared_without_a_fill_call() {
    for (len, fills) in [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 1), (9, 1)] {
        let mut v = vec![1.0; len];
        let before = super::SLICE_FILLS.with(std::cell::Cell::get);
        super::fill_nan(&mut v);
        assert!(v.iter().all(|x| x.is_nan()), "{len}: {v:?}");
        let made = super::SLICE_FILLS.with(std::cell::Cell::get) - before;
        assert_eq!(made, fills, "{len} slots");
    }
}

/// Under `evidence`, a slot's coefficient variances are the posterior's:
/// `S = (alpha X'X + lambda I)^-1` of the centred rows for the slopes,
/// `1 / (alpha n) + mean' S mean` for the intercept, NaN outside the slot's
/// columns.
#[test]
fn evidence_coefficient_variances_are_the_posteriors() {
    let n = 40;
    let mut m = EwRidge::new(evidence_cfg(vec![0.0])).unwrap();
    let mut s = 5;
    let mut rows = Vec::new();
    for _ in 0..n {
        let x = [2.0 * lcg(&mut s) - 1.0, 3.0 * lcg(&mut s) + 1.0];
        let y: [f64; 3] = std::array::from_fn(|j| {
            x[0] * (j as f64 + 1.0) - x[1] + 0.3 * (j as f64 + 1.0) * (lcg(&mut s) - 0.5)
        });
        m.step(&x, &y.map(Some), 1.0, 1.0);
        rows.push(x);
    }
    let (alpha, lambda) = (m.evidence_alpha().unwrap(), m.evidence_lambda().unwrap());
    let Some(crate::CoefVariance::Absolute(got)) = m.coef_variance() else {
        panic!("{:?}", m.coef_variance());
    };
    assert_eq!(got.len(), 6);
    for j in 0..3 {
        for (c, set) in [vec![0usize, 1], vec![0]].iter().enumerate() {
            let slot = 2 * j + c;
            let (a, l) = (alpha[slot], lambda[slot]);
            let p = set.len();
            let mean: Vec<f64> = set
                .iter()
                .map(|&f| rows.iter().map(|r| r[f]).sum::<f64>() / n as f64)
                .collect();
            let mut g = vec![0.0; p * p];
            for r in &rows {
                for i in 0..p {
                    for k in 0..p {
                        g[i * p + k] += a * (r[set[i]] - mean[i]) * (r[set[k]] - mean[k]);
                    }
                }
            }
            for i in 0..p {
                g[i * p + i] += l;
            }
            let cov = crate::oracle::inverse(&g);
            // `mean' S mean`, `S` the inverse of `g`.
            let level = 1.0 / (a * n as f64) + crate::oracle::quad_form(&g, &mean);
            let mut want = vec![f64::NAN; 3];
            want[0] = level;
            for (i, &f) in set.iter().enumerate() {
                want[f + 1] = cov[i * p + i];
            }
            for (got, want) in got[slot].iter().zip(&want) {
                assert!(
                    (got - want).abs() < 1e-9 * want || (got.is_nan() && want.is_nan()),
                    "slot {slot}: {:?} {want}",
                    got
                );
            }
        }
    }
}

/// A target whose weight is past the normal doubles counts as no rows (Kish's
/// size 0), so under `evidence` its coefficients have no variance. A decay
/// takes the sum of squared weights out of the doubles first, so the state
/// is one saved with such a weight.
#[test]
fn a_target_of_no_rows_has_no_evidence_variance() {
    let mut c = cfg(1);
    c.prior_weight = None;
    c.ridge = vec![0.0];
    c.evidence = Some(evidence::EvidenceCfg::default());
    c.target_gaps = TargetGaps::Pairwise;
    let mut m = EwRidge::new(c).unwrap();
    let mut s = 5;
    for _ in 0..10 {
        let x = [lcg(&mut s), lcg(&mut s)];
        m.step(&x, &[Some(x[0] - x[1] + lcg(&mut s))], 0.0, 1.0);
    }
    let variances = |m: &EwRidge| match m.coef_variance() {
        Some(crate::CoefVariance::Absolute(v)) => v[0].clone(),
        other => panic!("{other:?}"),
    };
    assert!(variances(&m).iter().all(|v| v.is_finite()));
    let mut st = m.state();
    let ModelState::EwRidge(inner) = &mut st.model else {
        unreachable!()
    };
    inner.acc.wj[0] = 1e-320;
    let m = EwRidge::restore(&st).unwrap();
    assert_eq!(m.error_sizes().0, [Some(0.0)]);
    let v = variances(&m);
    assert!(v.iter().all(|v| v.is_nan()), "{v:?}");
}

/// `support_coef_into` writes `support_coef`'s slots end to end and says it
/// did; before a fit, and for a bounded one, it says there is none.
#[test]
fn support_coef_into_writes_every_slot_end_to_end() {
    let mut c = cfg(3);
    c.prior_weight = None;
    c.feature_sets = vec![("ab".to_string(), vec![0, 1]), ("a".to_string(), vec![0])];
    let mut m = EwRidge::new(c).unwrap();
    let mut out = vec![7.0];
    assert!(!m.support_coef_into(&mut out) && out.is_empty());
    let mut s = 3;
    for _ in 0..12 {
        let x = [lcg(&mut s), lcg(&mut s)];
        m.step(&x, &[Some(x[0]), Some(x[1]), Some(x[0] + x[1])], 1.0, 1.0);
    }
    assert!(m.support_coef_into(&mut out));
    // A fresh list is sized for the slots before they are written, so it is
    // not grown on the way.
    let mut fresh = Vec::new();
    assert!(m.support_coef_into(&mut fresh));
    assert_eq!(fresh.capacity(), fresh.len());
    let slots = m.support_coef().unwrap();
    assert_eq!(slots.len(), 6);
    let want: Vec<u64> = slots.iter().flatten().map(|v| v.to_bits()).collect();
    assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);

    let mut c = cfg(1);
    c.prior_weight = None;
    c.constraint = Some(Constraint {
        lo: vec![0.0; 2],
        hi: vec![f64::INFINITY; 2],
        sum: None,
    });
    let mut bounded = EwRidge::new(c).unwrap();
    for i in 0..6 {
        bounded.step(&[i as f64, 1.0], &[Some(i as f64)], 1.0, 1.0);
    }
    assert!(!bounded.support_coef_into(&mut out) && out.is_empty());
}

/// The settled read is the read: it writes the fit's prediction.
#[test]
fn the_settled_read_writes_the_prediction() {
    let mut c = cfg(1);
    c.prior_weight = None;
    let mut m = EwRidge::new(c).unwrap();
    for i in 0..8 {
        let x = [i as f64, (i * i) as f64];
        m.step(&x, &[Some(1.0 + i as f64)], 1.0, 1.0);
    }
    let x = [2.5, -1.0];
    let want = m.predict(&x, 1.0);
    assert!(want.pred[0].is_finite());
    let mut got = Step::default();
    m.predict_settled_into(&x, &[None], 1.0, &mut got);
    assert_eq!(got.pred, want.pred);
}

/// A saved state whose rows' mean weights are not one to a target, each
/// above 0 and finite, is refused; so is a list of none.
#[test]
fn a_saved_state_with_mean_weights_that_do_not_fit_is_refused() {
    let mut m = EwRidge::new(cfg(1)).unwrap();
    for i in 0..6 {
        m.step(&[i as f64, 1.0], &[Some(i as f64)], 1.0, 3.0);
    }
    let restored = |sizes: Vec<f64>| {
        let mut st = m.state();
        let ModelState::EwRidge(inner) = &mut st.model else {
            unreachable!()
        };
        inner.own_size = Some(Box::new(sizes));
        EwRidge::restore(&st)
    };
    assert!(restored(vec![3.0]).is_ok());
    for bad in [
        vec![],
        vec![3.0, 3.0],
        vec![0.0],
        vec![-1.0],
        vec![f64::NAN],
    ] {
        match restored(bad.clone()) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{bad:?}: {e}"),
            other => panic!("{bad:?}: {other:?}"),
        }
    }
}

/// Under `target_gaps = "pairwise"` a target's error inflation is read at
/// its own rows' Kish size, `sqrt(1 + edf / n_j)`: of two targets on one
/// Gram, the one present on half the rows has twice the other's excess.
#[test]
fn a_pairwise_targets_inflation_is_read_at_its_own_rows() {
    let mut c = cfg(2);
    c.prior_weight = None;
    c.target_gaps = TargetGaps::Pairwise;
    let mut m = EwRidge::new(c).unwrap();
    let mut s = 17;
    for i in 0..40 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let second = (i % 2 == 0).then_some(x[1]);
        m.step(&x, &[Some(x[0]), second], 1.0, 1.0);
    }
    let mut out = Vec::new();
    assert!(m.error_inflation_into(&mut out));
    let (all, half) = (out[0] * out[0] - 1.0, out[1] * out[1] - 1.0);
    assert!(all > 0.0 && (half / all - 2.0).abs() < 1e-12, "{out:?}");
}

/// A dynamic prior under a relative ridge, through the origin: with `G` and
/// `b` the rows' sums, `(G + ridge diag(G) + tau I) beta = b + tau beta_p +
/// ridge diag(G) beta_0`. Beside an intercept (not penalised by the ridge,
/// penalised by the prior), bounds that do not bind leave the same fit.
#[test]
fn a_relative_ridge_and_a_dynamic_prior_solve_the_documented_system() {
    let (ridge, tau) = (0.5, 5.0);
    let mut s = 41;
    let rows: Vec<([f64; 2], f64)> = (0..25)
        .map(|_| {
            let x = [4.0 * lcg(&mut s) - 1.0, 9.0 * lcg(&mut s)];
            (x, 2.0 + x[0] - 0.5 * x[1] + lcg(&mut s))
        })
        .collect();
    let run = |c: EwRidgeCfg, prior: Vec<f64>| {
        let mut m = EwRidge::new(c).unwrap();
        m.set_ridge_relative(true).unwrap();
        m.set_dynamic_prior(Some(vec![prior])).unwrap();
        for (x, y) in &rows {
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        m.coefficients().unwrap()[0].clone()
    };
    let close = |got: &[f64], want: &[f64]| {
        assert!(
            got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-9),
            "{got:?} {want:?}"
        );
    };

    // Through the origin, with a fixed prior beside the dynamic one.
    let (c0, bp) = ([0.3, -0.4], [1.5, 0.25]);
    let mut c = cfg(1);
    c.fit_intercept = false;
    c.ridge = vec![ridge];
    c.coef_prior = Some(vec![c0.to_vec()]);
    let mut g = vec![0.0; 4];
    let mut b = vec![0.0; 2];
    for (x, y) in &rows {
        for i in 0..2 {
            b[i] += x[i] * y;
            for k in 0..2 {
                g[i * 2 + k] += x[i] * x[k];
            }
        }
    }
    for i in 0..2 {
        let pen = ridge * g[i * 2 + i];
        b[i] += pen * c0[i] + tau * bp[i];
        g[i * 2 + i] += pen + tau;
    }
    close(&run(c, bp.to_vec()), &crate::oracle::solve(&g, &b));

    // Beside an intercept, bounded far off the fit.
    let bp = [0.7, 1.5, 0.25];
    let mut c = cfg(1);
    c.ridge = vec![ridge];
    c.constraint = Some(Constraint {
        lo: vec![-1e9; 2],
        hi: vec![1e9; 2],
        sum: None,
    });
    let mut g = vec![0.0; 9];
    let mut b = vec![0.0; 3];
    let mean: [f64; 2] =
        std::array::from_fn(|i| rows.iter().map(|r| r.0[i]).sum::<f64>() / rows.len() as f64);
    for (x, y) in &rows {
        let z = [1.0, x[0], x[1]];
        for i in 0..3 {
            b[i] += z[i] * y;
            for k in 0..3 {
                g[i * 3 + k] += z[i] * z[k];
            }
        }
        for i in 0..2 {
            g[(i + 1) * 3 + i + 1] += ridge * (x[i] - mean[i]) * (x[i] - mean[i]);
        }
    }
    for i in 0..3 {
        g[i * 3 + i] += tau;
        b[i] += tau * bp[i];
    }
    close(&run(c, bp.to_vec()), &crate::oracle::solve(&g, &b));
}

/// A target's Kish size on the accumulator is that of the rows it has
/// learned: `(sum w)^2 / sum w^2`.
#[test]
fn a_targets_kish_size_is_its_own_rows() {
    let mut m = EwRidge::new(cfg(2)).unwrap();
    for (i, w) in [1.0, 3.0, 2.0].into_iter().enumerate() {
        let x = [i as f64, 1.0 - i as f64];
        m.step(&x, &[Some(1.0), (i == 1).then_some(2.0)], 1.0, w);
    }
    let size = m.target_kish_acc(0).unwrap();
    assert!((size - 36.0 / 14.0).abs() < 1e-12, "{size}");
    assert_eq!(m.target_kish_acc(1), Some(1.0));
}

/// The floor of a row a coefficient is met by a size within rounding of it
/// (three rows of weight 0.01 read `2.9999999999999996`), and not by one
/// short of it by more.
#[test]
fn a_size_a_rounding_short_of_a_row_a_coefficient_meets_the_floor() {
    let mut c = cfg(1);
    c.prior_weight = None;
    let m = EwRidge::new(c).unwrap();
    // Two features and an intercept.
    assert!(m.kish_floor_met(Some(3.0)));
    assert!(m.kish_floor_met(Some(2.999_999_999_999_999_6)));
    assert!(!m.kish_floor_met(Some(2.999)));
    assert!(!m.kish_floor_met(None));
}

/// A due solve is passed below `(1 - s)(1 - 2^-16)` of the floor (`s` the
/// share), and run at it: here the floor is the two coefficients, the share
/// a half.
#[test]
fn a_due_solve_at_the_margin_under_the_floor_is_run() {
    use super::unread::{SOLVED, UNREAD};
    let margin = 1.0 - 2f64.powi(-16);
    for (w, run) in [(margin, true), (margin * (1.0 - 1e-12), false)] {
        let mut c = cfg(1);
        c.n_features = 1;
        c.prior_weight = None;
        c.min_weight = 8.0;
        c.solve_share = Some(0.5);
        c.solve_every = 1.0;
        c.max_rows_between_solves = u32::MAX;
        let mut m = EwRidge::new(c).unwrap();
        let (solved, unread) = (SOLVED.with(|c| c.get()), UNREAD.with(|c| c.get()));
        m.step(&[1.0], &[Some(2.0)], 1.0, w);
        assert_eq!(
            (
                SOLVED.with(|c| c.get()) - solved,
                UNREAD.with(|c| c.get()) - unread
            ),
            if run { (1, 0) } else { (0, 1) },
            "weight {w}"
        );
    }
}

/// A window's mean weight of a target is read from the rows inside it;
/// where the sums at its edge cancel to no positive count and mean, it is
/// the mean over every row so far.
#[test]
fn a_window_whose_sums_cancel_reads_the_mean_over_every_row() {
    let mut c = cfg(1);
    c.window = Some(3.0);
    let mut m = EwRidge::new(c).unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.2, 0.6, -0.1]]))
        .unwrap();
    for i in 0..8 {
        m.stamp_next(Stamp::from(i as f64));
        m.step(&[i as f64, 1.0], &[Some(i as f64)], 1.0, 5.0);
        m.settle(Stamp::from(i as f64 + 0.5));
    }
    let edge = |m: &EwRidge| {
        let win = m.win.as_ref().unwrap();
        let (f, old) = win.snaps.cut(win.clock, m.cfg.decay, 0).unwrap();
        (
            f,
            old.acc.weight_of(0),
            crate::own_size::of(&old.own_size, 0),
        )
    };
    let (f, w_old, m_old) = edge(&m);
    assert_eq!((f, m_old), (1.0, 5.0));
    // The weight and the rows' mean weight set so the window's sum and count
    // are what rounding can leave: of (W_R, count), only both above 0 is a
    // mean.
    for (w, live, want) in [
        // Rows inside: (10 / 2 - 1) rows' 5 units of weight.
        (
            w_old + 5.0,
            2.0,
            5.0 / ((w_old + 5.0) / 2.0 - w_old / m_old),
        ),
        // A negative count and a negative sum, whose ratio is positive.
        (w_old * 0.5, 2.0 * m_old, 2.0 * m_old),
        // No sum left over a positive count.
        (w_old, 0.5 * m_old, 0.5 * m_old),
    ] {
        m.acc.wj[0] = w;
        m.own_size = Some(Box::new(vec![live]));
        let got = m.prior_unit(0);
        assert!(
            (got - want).abs() < 1e-12 * want,
            "{w} {live}: {got} {want}"
        );
    }
}

/// `predict_at` reads the fit at the stamp it is handed; `emptied` says
/// whether the last read found the window with no row.
#[test]
fn a_read_at_a_stamp_predicts_and_says_when_the_window_is_empty() {
    let mut c = cfg(1);
    c.prior_weight = None;
    c.window = Some(4.0);
    let mut m = EwRidge::new(c).unwrap();
    for i in 0..10 {
        m.stamp_next(Stamp::from(i as f64));
        m.step(&[i as f64, 1.0], &[Some(1.0 + i as f64)], 1.0, 1.0);
    }
    m.settle(Stamp::from(10.0));
    assert!(!m.emptied());
    // A read at 12 is the read of the model settled there, where two rows
    // more have left the window.
    let (x, now) = ([2.0, 1.0], Stamp::from(12.0));
    let mut settled = m.clone();
    settled.settle(now);
    let (mut got, mut want) = (Step::default(), Step::default());
    m.predict_at(&x, 1.0, now, &mut got);
    settled.predict_into(&x, 1.0, &mut want);
    assert!(got.pred[0].is_finite(), "{got:?}");
    assert_eq!(got.pred, want.pred);
    m.settle(Stamp::from(1000.0));
    assert!(m.emptied());
}

/// Under a decay, a prior's share of each target moves with the clock alone,
/// and a read solves again past the schedule's share of it (0 on a row
/// cadence): a read at the stamp the fit was solved at, where no share has
/// moved, does not.
#[test]
fn a_read_that_moves_no_prior_share_solves_nothing() {
    let mut c = cfg(1);
    c.decay = Decay::Halflife(10.0);
    let mut m = EwRidge::new(c).unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.2, 0.6, -0.1]]))
        .unwrap();
    for i in 0..8 {
        m.stamp_next(Stamp::from(i as f64));
        m.step(&[i as f64, 1.0], &[Some(i as f64)], 1.0, 1.0);
    }
    assert!(m.settle_at(Stamp::from(8.0)));
    let solves = m.solves();
    assert!(!m.settle_at(Stamp::from(8.0)));
    assert_eq!(m.solves(), solves);
    // Past it the share has moved, and the read solves.
    assert!(m.settle_at(Stamp::from(9.0)));
    assert_eq!(m.solves(), solves + 1);
}
