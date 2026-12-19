use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
}

fn cfg(p: usize, k: usize) -> FmCfg {
    FmCfg {
        n_features: p,
        n_factors: k,
        learning_rate: 0.05,
        seed: 7,
        ..FmCfg::default()
    }
}

/// A planted FM: `y = 0.5 + x·w + Σ_{i<j} ⟨u_i, u_j⟩ x_i x_j + noise`.
fn planted(p: usize, n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    let mut s = seed;
    let w: Vec<f64> = (0..p).map(|_| lcg(&mut s)).collect();
    let u: Vec<Vec<f64>> = (0..p)
        .map(|_| (0..2).map(|_| lcg(&mut s)).collect())
        .collect();
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..p).map(|_| lcg(&mut s)).collect();
            let mut y = 0.5;
            for i in 0..p {
                y += w[i] * x[i];
                for j in i + 1..p {
                    y += (u[i][0] * u[j][0] + u[i][1] * u[j][1]) * x[i] * x[j];
                }
            }
            (x, y + 0.05 * lcg(&mut s))
        })
        .collect()
}

/// The score written as the pairs' sum, longhand: the definition the
/// `O(pk)` identity rewrites.
fn longhand(m: &Fm, j: usize, x: &[f64]) -> f64 {
    let c = m.cfg();
    let (k, nf) = (c.n_factors, c.n_fields());
    let off = usize::from(c.fit_intercept);
    let b = &m.beta[j];
    let v = &m.latent[j];
    let mut r = if off == 1 { b[0] } else { 0.0 };
    for i in 0..x.len() {
        r += b[off + i] * x[i];
    }
    let field = |i: usize| c.fields.as_ref().map_or(0, |f| f[i] as usize);
    for i in 0..x.len() {
        for jj in i + 1..x.len() {
            let a = &v[(i * nf + field(jj)) * k..][..k];
            let bb = &v[(jj * nf + field(i)) * k..][..k];
            r += a.iter().zip(bb).map(|(p, q)| p * q).sum::<f64>() * x[i] * x[jj];
        }
    }
    r
}

#[test]
fn the_score_is_the_pairs_sum() {
    for fields in [None, Some(vec![0, 1, 1, 2, 0])] {
        let mut m = Fm::new(FmCfg {
            fields,
            ..cfg(5, 3)
        })
        .unwrap();
        for (x, y) in planted(5, 40, 3) {
            let got = m.predict(&x, 1.0).pred[0];
            let want = longhand(&m, 0, &x);
            assert!(
                (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
                "{got} vs {want}"
            );
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
    }
}

/// The step against the loss's gradient by central differences: at a
/// tiny rate, every parameter moves by `−lr` times its derivative.
#[test]
fn the_step_is_the_losss_gradient() {
    for (fields, loss) in [
        (None, FmLoss::Squared),
        (Some(vec![0, 1, 0, 2]), FmLoss::Squared),
        (None, FmLoss::Logistic),
        (Some(vec![1, 0, 0, 1]), FmLoss::Logistic),
    ] {
        let c = FmCfg {
            fields,
            loss,
            learning_rate: 1e-6,
            l2: 0.3,
            l2_latent: 0.2,
            clip_gradient: f64::INFINITY,
            init_std: 0.4,
            ..cfg(4, 3)
        };
        let mut m = Fm::new(c.clone()).unwrap();
        let mut s = 11;
        for _ in 0..5 {
            let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
            let y = if loss == FmLoss::Logistic { 1.0 } else { 0.7 };
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        let x = [0.3, -0.8, 0.5, 0.9];
        let y = if loss == FmLoss::Logistic { 0.0 } else { 1.3 };
        // The penalised loss, as a function of the parameters.
        let loss_at = |m: &Fm| {
            let r = longhand(m, 0, &x);
            let data = match loss {
                FmLoss::Squared => 0.5 * (r - y) * (r - y),
                FmLoss::Logistic => (1.0 + r.exp()).ln() - y * r,
            };
            let nf = c.n_fields();
            let read = |i: usize, g: usize| {
                c.fields
                    .as_ref()
                    .map_or(true, |f| (0..4).any(|j| j != i && f[j] as usize == g))
            };
            let mut pen = 0.5 * 0.3 * m.beta[0][1..].iter().map(|b| b * b).sum::<f64>();
            for i in 0..4 {
                for g in 0..nf {
                    if read(i, g) {
                        let at = (i * nf + g) * 3;
                        pen +=
                            0.5 * 0.2 * m.latent[0][at..at + 3].iter().map(|v| v * v).sum::<f64>();
                    }
                }
            }
            data + pen
        };
        let before = m.clone();
        m.step(&x, &[Some(y)], 1.0, 1.0);
        let h = 1e-6;
        let all = |m: &Fm| -> Vec<f64> { m.beta[0].iter().chain(&m.latent[0]).copied().collect() };
        let (b0, b1) = (all(&before), all(&m));
        for c in 0..b0.len() {
            let mut up = before.clone();
            let mut dn = before.clone();
            let set = |mm: &mut Fm, d: f64| {
                let kt = mm.beta[0].len();
                if c < kt {
                    mm.beta[0][c] += d;
                } else {
                    mm.latent[0][c - kt] += d;
                }
            };
            set(&mut up, h);
            set(&mut dn, -h);
            let grad = (loss_at(&up) - loss_at(&dn)) / (2.0 * h);
            let moved = (b0[c] - b1[c]) / 1e-6;
            assert!(
                (moved - grad).abs() < 1e-5 * (1.0 + grad.abs()),
                "{loss:?} coordinate {c}: {moved} vs {grad}"
            );
        }
    }
}

#[test]
fn a_planted_machine_is_learned() {
    let data = planted(6, 6000, 5);
    for schedule in [
        LearningRate::Constant,
        LearningRate::AdaGrad,
        LearningRate::InvScaling { power: 0.25 },
    ] {
        let lr = if schedule == LearningRate::AdaGrad {
            0.1
        } else {
            0.05
        };
        let mut m = Fm::new(FmCfg {
            schedule,
            learning_rate: lr,
            ..cfg(6, 4)
        })
        .unwrap();
        let (mut head, mut tail) = (0.0, 0.0);
        let mut var = 0.0;
        for (i, (x, y)) in data.iter().enumerate() {
            let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            if i < 500 {
                head += (y - p).powi(2);
            } else if i >= 5500 {
                tail += (y - p).powi(2);
                var += (y - 0.5).powi(2);
            }
        }
        assert!(tail < 0.1 * head, "{schedule:?}: {tail} vs {head}");
        assert!(tail < 0.15 * var, "{schedule:?}: R² short, {tail} of {var}");
    }
}

#[test]
fn a_logistic_machine_classifies_an_interaction() {
    // The label is the sign of x0·x1, which no linear score separates.
    let mut m = Fm::new(FmCfg {
        loss: FmLoss::Logistic,
        learning_rate: 0.2,
        init_std: 0.3,
        ..cfg(3, 2)
    })
    .unwrap();
    let mut s = 9;
    let mut right = 0;
    for i in 0..8000 {
        let x: Vec<f64> = (0..3).map(|_| lcg(&mut s)).collect();
        let y = f64::from(x[0] * x[1] > 0.0);
        let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        assert!((0.0..=1.0).contains(&p));
        if i >= 7000 && (p > 0.5) == (y == 1.0) {
            right += 1;
        }
    }
    assert!(right > 900, "{right} of 1000");
}

#[test]
fn predict_is_the_step_and_a_zero_weight_row_teaches_nothing() {
    let c = FmCfg {
        n_targets: 2,
        decay: Decay::Halflife(30.0),
        schedule: LearningRate::AdaGrad,
        fields: Some(vec![0, 1, 1]),
        ..cfg(3, 2)
    };
    let mut a = Fm::new(c.clone()).unwrap();
    let mut b = Fm::new(c).unwrap();
    let mut s = 1;
    for i in 0..300 {
        let x: Vec<f64> = (0..3).map(|_| lcg(&mut s)).collect();
        let y = [Some(x[0] * x[1]), (i % 3 != 0).then_some(x[2])];
        let p = a.predict(&x, 1.0);
        let st = a.step(&x, &y, 1.0, 1.0);
        assert_eq!(p.n_eff.to_bits(), st.n_eff.to_bits());
        for (u, v) in p.pred.iter().zip(&st.pred) {
            assert_eq!(u.to_bits(), v.to_bits());
        }
        b.step(&x, &y, 1.0, 1.0);
    }
    // At no decay a zero-weight row leaves every number where it was.
    let mut a = Fm::new(cfg(3, 2)).unwrap();
    a.step(&[0.1, 0.2, 0.3], &[Some(1.0)], 1.0, 1.0);
    let before = a.clone();
    a.step(&[0.5, -0.2, 0.3], &[Some(4.0)], 1.0, 0.0);
    assert_eq!(a, before);
}

#[test]
fn a_zero_weight_first_row_leaves_no_nan() {
    let mut m = Fm::new(FmCfg {
        decay: Decay::Halflife(5.0),
        ..cfg(2, 2)
    })
    .unwrap();
    let s = m.step(&[1.0, 2.0], &[Some(3.0)], 1.0, 0.0);
    assert_eq!(s.n_eff, 0.0);
    assert!(m.beta[0].iter().chain(&m.latent[0]).all(|v| v.is_finite()));
    assert_eq!(m.w_sum, 0.0);
}

#[test]
fn weights_times_a_power_of_two_fit_alike() {
    let data = planted(4, 400, 2);
    let mut one = Fm::new(cfg(4, 3)).unwrap();
    let mut four = Fm::new(cfg(4, 3)).unwrap();
    for (x, y) in &data {
        let p = one.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        let q = four.step(x, &[Some(*y)], 1.0, 4.0).pred[0];
        assert_eq!(p.to_bits(), q.to_bits());
    }
    assert_eq!(one.beta, four.beta);
    assert_eq!(one.latent, four.latent);
}

#[test]
fn the_draws_are_the_seeds_the_groups_and_the_targets() {
    let at = |seed, group_hash, slot| {
        Fm::new(FmCfg {
            n_targets: 2,
            seed,
            group_hash,
            slot,
            ..cfg(3, 4)
        })
        .unwrap()
        .latent
    };
    let a = at(1, 2, 3);
    assert_eq!(a, at(1, 2, 3));
    assert_ne!(a, at(2, 2, 3));
    assert_ne!(a, at(1, 3, 3));
    assert_ne!(a, at(1, 2, 4));
    assert_ne!(a[0], a[1]);
    // N(0, 0.1²): over many draws, a spread near 0.1.
    let many = Fm::new(FmCfg {
        n_features: 100,
        n_factors: 100,
        max_state_bytes: Some(1 << 20),
        ..cfg(100, 100)
    })
    .unwrap();
    let v = &many.latent[0];
    let sd = (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
    assert!((sd - 0.1).abs() < 0.002, "{sd}");
}

#[test]
fn a_step_that_would_not_be_finite_teaches_nothing() {
    let mut m = Fm::new(FmCfg {
        learning_rate: 1e300,
        clip_gradient: f64::INFINITY,
        ..cfg(2, 2)
    })
    .unwrap();
    let before = m.clone();
    m.step(&[1e100, 1e100], &[Some(1e100)], 1.0, 1.0);
    assert_eq!(m.beta, before.beta);
    assert_eq!(m.latent, before.latent);
    assert_eq!(m.w_sum, 1.0);
}

#[test]
fn adagrads_sums_decay_on_the_clock() {
    let mut m = Fm::new(FmCfg {
        schedule: LearningRate::AdaGrad,
        decay: Decay::Halflife(1.0),
        ..cfg(2, 2)
    })
    .unwrap();
    m.step(&[1.0, -1.0], &[Some(2.0)], 1.0, 1.0);
    let g = m.g2[0].clone();
    assert!(g.iter().any(|&v| v > 0.0));
    m.step(&[1.0, -1.0], &[None], 2.0, 1.0);
    for (a, b) in g.iter().zip(&m.g2[0]) {
        assert_eq!(a * 0.25, *b);
    }
}

#[test]
fn each_setting_is_refused_by_name() {
    let refused = |c: FmCfg, word: &str| {
        let e = Fm::new(c).unwrap_err();
        assert!(e.contains(word), "{e}");
    };
    refused(
        FmCfg {
            n_targets: 0,
            ..cfg(2, 2)
        },
        "target",
    );
    refused(
        FmCfg {
            n_features: 0,
            ..cfg(2, 2)
        },
        "feature",
    );
    refused(cfg(2, 0), "n_factors");
    refused(
        FmCfg {
            learning_rate: 0.0,
            ..cfg(2, 2)
        },
        "learning_rate",
    );
    refused(
        FmCfg {
            schedule: LearningRate::Optimal,
            ..cfg(2, 2)
        },
        "optimal",
    );
    refused(
        FmCfg {
            schedule: LearningRate::InvScaling { power: -1.0 },
            ..cfg(2, 2)
        },
        "power",
    );
    refused(
        FmCfg {
            l2: -1.0,
            ..cfg(2, 2)
        },
        "l2",
    );
    refused(
        FmCfg {
            l2_latent: f64::NAN,
            ..cfg(2, 2)
        },
        "l2_latent",
    );
    refused(
        FmCfg {
            clip_gradient: 0.0,
            ..cfg(2, 2)
        },
        "clip_gradient",
    );
    refused(
        FmCfg {
            init_std: 0.0,
            ..cfg(2, 2)
        },
        "init_std",
    );
    refused(
        FmCfg {
            min_weight: -1.0,
            ..cfg(2, 2)
        },
        "min_weight",
    );
    refused(
        FmCfg {
            fields: Some(vec![0]),
            ..cfg(2, 2)
        },
        "one field per feature",
    );
    refused(
        FmCfg {
            fields: Some(vec![0, 2]),
            ..cfg(2, 2)
        },
        "field 1 has no feature",
    );
    refused(
        FmCfg {
            decay: Decay::Halflife(0.0),
            ..cfg(2, 2)
        },
        "half_life",
    );
    refused(
        FmCfg {
            max_state_bytes: Some(0),
            ..cfg(2, 2)
        },
        "max_state_bytes",
    );
}

#[test]
fn the_state_is_its_stated_size_and_held_to_the_cap() {
    let c = FmCfg {
        n_targets: 2,
        ..cfg(50, 8)
    };
    // 8·m·(1 + p + pk) and the weights: 2 × 451 numbers, 2 weights, n_eff.
    assert_eq!(c.state_bytes(), Some(8 * (2 * 452 + 1)));
    let ada = FmCfg {
        schedule: LearningRate::AdaGrad,
        ..c.clone()
    };
    assert_eq!(ada.state_bytes(), Some(8 * (2 * (2 * 451 + 1) + 1)));
    let ffm = FmCfg {
        fields: Some((0..50).map(|i| i % 10).collect()),
        ..c.clone()
    };
    assert_eq!(
        ffm.state_bytes(),
        Some(8 * (2 * (51 + 50 * 10 * 8 + 1) + 1))
    );
    let need = c.state_bytes().unwrap();
    assert!(
        Fm::new(FmCfg {
            max_state_bytes: Some(need),
            ..c.clone()
        })
        .is_ok()
    );
    let e = Fm::new(FmCfg {
        max_state_bytes: Some(need - 1),
        ..c.clone()
    })
    .unwrap_err();
    assert!(e.contains(&format!("at least {need}")), "{e}");
    // A field-aware machine of 200 features in 50 fields is past 256 KB.
    let e = Fm::new(FmCfg {
        fields: Some((0..200).map(|i| i % 50).collect()),
        ..cfg(200, 10)
    })
    .unwrap_err();
    assert!(e.contains("n_factors"), "{e}");
}

#[test]
fn a_state_round_trips_and_goes_on_to_the_bit() {
    let c = FmCfg {
        n_targets: 2,
        schedule: LearningRate::AdaGrad,
        decay: Decay::Halflife(40.0),
        fields: Some(vec![0, 0, 1]),
        ..cfg(3, 2)
    };
    let mut a = Fm::new(c).unwrap();
    let data = planted(3, 200, 4);
    for (x, y) in &data[..100] {
        a.step(x, &[Some(*y), Some(-y)], 1.0, 0.5);
    }
    let mut b = Fm::restore(&a.state()).unwrap();
    assert_eq!(a, b);
    for (x, y) in &data[100..] {
        let p = a.step(x, &[Some(*y), None], 1.0, 1.5).pred;
        let q = b.step(x, &[Some(*y), None], 1.0, 1.5).pred;
        assert_eq!(p, q);
    }
}

#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let m = Fm::new(FmCfg {
        schedule: LearningRate::AdaGrad,
        ..cfg(3, 2)
    })
    .unwrap();
    let edits: [fn(&mut Fm); 6] = [
        |m| m.beta[0].pop().map(drop).unwrap_or(()),
        |m| m.latent[0].push(0.0),
        |m| m.g2.clear(),
        |m| m.w_target.push(0.0),
        |m| m.latent[0][0] = f64::NAN,
        |m| m.w_sum = -1.0,
    ];
    for edit in edits {
        let mut bad = m.clone();
        edit(&mut bad);
        let e = Fm::restore(&State::new(ModelState::Fm(Box::new(bad)))).unwrap_err();
        assert!(e.to_string().contains("damaged"), "{e}");
    }
}

#[test]
fn min_weight_withholds_each_target_on_its_own_weight() {
    let mut m = Fm::new(FmCfg {
        n_targets: 2,
        min_weight: 3.0,
        ..cfg(2, 2)
    })
    .unwrap();
    for i in 0..6 {
        let s = m.step(
            &[0.1, 0.2],
            &[Some(1.0), (i % 2 == 0).then_some(1.0)],
            1.0,
            1.0,
        );
        assert_eq!(s.pred[0].is_nan(), i < 3, "row {i}");
        assert_eq!(s.pred[1].is_nan(), i < 5, "row {i}");
    }
}
