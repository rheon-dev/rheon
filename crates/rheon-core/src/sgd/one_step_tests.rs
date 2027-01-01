//! One step for every option (review 584, M6-7 and M6-10): `average` reads
//! its prediction from the averaged fit and folds the row's iterate into it,
//! and moves nothing else. Stepped beside the same configuration without
//! it, the live fit -- coefficients, AdaGrad's sums, the scaler, the
//! warm-up, the residual scale, the level and the target weights -- is the
//! same to the bit on every row: through the warm-up and the held path,
//! under a constraint, under AdaGrad, a Huber refit and rows of weight 0.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn cfg(loss: SgdLoss, schedule: LearningRate, standardize: bool) -> SgdCfg {
    SgdCfg {
        n_features: 3,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(80.0),
        loss,
        learning_rate: 0.02,
        schedule,
        l2: 1e-3,
        min_weight: 2.0,
        clip_gradient: 1e3,
        constraint: None,
        standardize,
        strict_binary: false,
        huber_scale: if matches!(loss, SgdLoss::Huber { .. }) {
            crate::HuberScale::Mad
        } else {
            crate::HuberScale::Rms
        },
        huber_scale_decay: None,
        refit_rows: if matches!(loss, SgdLoss::Huber { .. }) {
            40
        } else {
            0
        },
        target_spread: true,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

/// The live fit, everything but the average.
fn live(m: &Sgd) -> String {
    format!(
        "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        m.beta, m.g2, m.scaler, m.warmup, m.sig2, m.wsig, m.level, m.w_target, m.w_sum, m.mad
    )
}

#[test]
fn average_moves_nothing_but_the_average() {
    let huber = SgdLoss::Huber { delta: 1.345 };
    let cases = [
        cfg(SgdLoss::Squared, LearningRate::Constant, true),
        cfg(SgdLoss::Squared, LearningRate::AdaGrad, true),
        cfg(huber, LearningRate::Constant, true),
        cfg(huber, LearningRate::AdaGrad, false),
        cfg(
            SgdLoss::Poisson,
            LearningRate::InvScaling { power: 0.5 },
            true,
        ),
        SgdCfg {
            constraint: Some(Constraint {
                lo: vec![-0.5, 0.0, -1.0],
                hi: vec![1.0, 2.0, 0.5],
                sum: None,
            }),
            ..cfg(SgdLoss::Squared, LearningRate::Constant, true)
        },
    ];
    for c in cases {
        let mut plain = Sgd::new(c.clone()).unwrap();
        let mut avg = Sgd::new(SgdCfg {
            average: true,
            ..c.clone()
        })
        .unwrap();
        let mut s = 17u64;
        let mut switched_at = None;
        for i in 0..300 {
            let x = [
                2.0 + lcg(&mut s),
                -1.0 + 3.0 * lcg(&mut s),
                0.5 * lcg(&mut s),
            ];
            let mut y = 1.0 + 0.8 * x[0] - 0.4 * x[1] + x[2] + 0.2 * lcg(&mut s);
            if matches!(c.loss, SgdLoss::Poisson) {
                y = (0.3 * x[0]).exp().round();
            }
            if i % 37 == 11 {
                y += 30.0;
            }
            let w = if i % 19 == 5 { 0.0 } else { 1.0 };
            let ys = [Some(y), (i % 7 != 3).then_some(-y)];
            let a = plain.step(&x, &ys, 1.0, w);
            let b = avg.step(&x, &ys, 1.0, w);
            assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "{c:?} row {i}");
            assert_eq!(live(&plain), live(&avg), "{c:?} row {i}");
            if switched_at.is_none() && plain.warmup.switched() {
                switched_at = Some(i);
            }
        }
        if c.standardize {
            assert!(switched_at.is_some(), "{c:?}: the held path is reached");
        }
        if !plain.refit.is_empty() {
            assert!(plain.refit_status().iter().all(|r| r.done), "{c:?}");
        }
    }
}

/// A held row read at its own weight is learned by its read (review 584,
/// M6-6): the read's `z`, means and scales, and the scaler it leaves -- each
/// mean's pair, each centred moment and the weight -- are those of the read
/// followed by `EwDiag::update`, to the bit, at every width from 1 to 20
/// features (the lanes and their tail on an x86-64 CPU with AVX2 from 12),
/// with and without an intercept, across decays that leave the history a
/// small share (`a·d` deviations) and one that forgets it (the read alone).
#[test]
fn a_row_learned_by_its_read_is_the_row_read_then_learned() {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut s = 41u64;
    let mut learned = 0usize;
    for n in 1..=20usize {
        for off in [0usize, 1] {
            let k = n + off;
            let mut sc = EwDiag::new(k);
            for i in 0..30 {
                let row: Vec<f64> = (0..k)
                    .map(|f| {
                        if f < off {
                            1.0
                        } else {
                            f as f64 + 3.0 * lcg(&mut s)
                        }
                    })
                    .collect();
                sc.update(&row, 0.97, 0.5 + f64::from(i % 3));
            }
            for (lam, w, floor) in [
                (0.97, 1.0, 1.0),
                (0.5, 2.5, 0.0),
                (1e-4, 1.0, 0.0),
                (0.0, 1.0, 0.0),
                (1.0, 0.0, 0.0),
            ] {
                let raw: Vec<f64> = (0..k)
                    .map(|f| {
                        if f < off {
                            1.0
                        } else {
                            -2.0 + f as f64 * lcg(&mut s)
                        }
                    })
                    .collect();
                let (mut za, mut ma, mut sa) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                let (mut zb, mut mb, mut sb) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                let mut read_then = sc.clone();
                standardize_row(
                    &read_then,
                    off,
                    &raw[off..],
                    lam,
                    w,
                    floor,
                    &mut za,
                    &mut ma,
                    &mut sa,
                );
                let factor = scaler_decay(&read_then, lam, w, floor);
                read_then.update(&raw, factor, w);
                let mut by_read = sc.clone();
                let got = standardize_row_learning(
                    &mut by_read,
                    off,
                    &raw,
                    lam,
                    w,
                    floor,
                    &mut zb,
                    &mut mb,
                    &mut sb,
                );
                let what = format!("{n} features, intercept {off}, lam {lam}, w {w}");
                assert_eq!(
                    (bits(&za), bits(&ma), bits(&sa)),
                    (bits(&zb), bits(&mb), bits(&sb)),
                    "{what}"
                );
                match got {
                    Some(f) => {
                        learned += 1;
                        assert_eq!(f.to_bits(), factor.to_bits(), "{what}");
                        let (h1, l1, c1) = read_then.parts();
                        let (h2, l2, c2) = by_read.parts();
                        assert_eq!(
                            (bits(h1), bits(l1), bits(c1)),
                            (bits(h2), bits(l2), bits(c2)),
                            "{what}"
                        );
                        assert_eq!(
                            read_then.n_eff().to_bits(),
                            by_read.n_eff().to_bits(),
                            "{what}"
                        );
                    }
                    None => assert!(lam == 0.0 || w == 0.0, "{what}"),
                }
            }
        }
    }
    assert_eq!(learned, 20 * 2 * 3);
}
