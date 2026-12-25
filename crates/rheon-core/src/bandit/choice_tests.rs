//! How a [`Bandit`] scores and chooses: the noise scale's identification, the
//! width's bound, the draws, the tie between arms, the exploration
//! probability, the coefficients against the scores, what a forgotten history
//! leaves, and what a restored state must hold.

use super::*;

fn cfg(n_features: usize, n_arms: usize, policy: BanditPolicy) -> BanditCfg {
    BanditCfg {
        n_features,
        n_arms,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        policy,
        alpha: 1.0,
        epsilon: 0.1,
        ridge: 1.0,
        min_weight: 0.0,
        seed: 7,
        group_hash: 0,
        slot: 0,
        max_state_bytes: None,
        alpha_auto: false,
        scale_free: true,
        confidence: None,
    }
}

fn bandit(c: BanditCfg) -> Bandit {
    Bandit::new(c).unwrap()
}

/// One learned row of weight 1: the reward `y` of `arm` at `x`.
fn learn(b: &mut Bandit, x: &[f64], y: f64, arm: usize) -> Step {
    b.step(x, &[Some(y), Some(arm as f64)], 1.0, 1.0)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * b.abs()
}

fn equi(b: &Bandit) -> &EquiState {
    b.equi.as_ref().unwrap()
}

/// The first normals of the draw at row `n`: one a basis coordinate, arm by
/// arm.
fn normals(c: &BanditCfg, n: u64, count: usize) -> Vec<f64> {
    let stream = DrawStream::new(c.seed, c.group_hash, c.slot);
    let mut reader = stream.reader(LANE_POLICY_NORMAL, n, 0);
    (0..count).map(|_| reader.next_normal()).collect()
}

// ---- settings ----

/// A state saved by a bandit without the scale-free prior omits the fields
/// that prior added, and one with it writes them.
#[test]
fn a_legacy_config_is_written_without_the_scale_free_fields() {
    let written = |c: &BanditCfg| {
        let bytes = rmp_serde::to_vec_named(c).unwrap();
        ["alpha_auto", "scale_free"]
            .map(|key| bytes.windows(key.len()).any(|w| w == key.as_bytes()))
    };
    let legacy = BanditCfg {
        scale_free: false,
        ..cfg(1, 2, BanditPolicy::Linucb)
    };
    assert_eq!(written(&legacy), [false, false]);
    let auto = BanditCfg {
        alpha_auto: true,
        ..cfg(1, 2, BanditPolicy::Linucb)
    };
    assert_eq!(written(&auto), [true, true]);
}

/// A refusal that turns on the policy names it, and a numeric `alpha` is
/// refused below 0 or not finite, where `alpha` is used.
#[test]
fn a_refusal_names_the_policy_and_alpha_is_held_to_its_range() {
    let refused = |c: BanditCfg| Bandit::new(c).map(|_| ()).unwrap_err();
    let err = refused(BanditCfg {
        confidence: Some(0.9),
        ..cfg(1, 2, BanditPolicy::Lints)
    });
    assert!(err.contains("policy=\"lints\""), "{err}");
    let err = refused(BanditCfg {
        alpha_auto: true,
        ..cfg(1, 2, BanditPolicy::EpsilonGreedy)
    });
    assert!(err.contains("policy=\"epsilon_greedy\""), "{err}");
    for alpha in [-1.0, f64::INFINITY, f64::NAN] {
        let err = refused(BanditCfg {
            alpha,
            ..cfg(1, 2, BanditPolicy::Linucb)
        });
        assert!(err.contains("alpha"), "{alpha}: {err}");
    }
    for alpha in [0.0, 2.0] {
        assert!(
            Bandit::new(BanditCfg {
                alpha,
                ..cfg(1, 2, BanditPolicy::Linucb)
            })
            .is_ok()
        );
    }
    // `alpha = "auto"` reads no number.
    let auto = BanditCfg {
        alpha: -1.0,
        alpha_auto: true,
        ..cfg(1, 2, BanditPolicy::Linucb)
    };
    assert!(Bandit::new(auto).is_ok());
}

// ---- the choice ----

/// While the noise scale is unidentified, a policy that explores by width
/// pulls the arm with the least learned weight: at a numeric `alpha` above 0,
/// and under Thompson sampling.
#[test]
fn an_unidentified_noise_pulls_the_least_pulled_arm() {
    for (policy, alpha) in [(BanditPolicy::Linucb, 2.0), (BanditPolicy::Lints, 1.0)] {
        let mut b = bandit(BanditCfg {
            alpha,
            ..cfg(1, 3, policy)
        });
        for arm in [0, 0, 1] {
            learn(&mut b, &[1.0], 4.0, arm);
        }
        assert_eq!(b.sigma_hat(), None, "{policy:?}");
        assert_eq!(b.predict(&[1.0], 1.0).pred[0], 2.0, "{policy:?}");
    }
}

/// Once the scale is identified the arm of the highest score is chosen, the
/// least pulled arm no more than any other.
#[test]
fn an_identified_noise_chooses_the_highest_score() {
    let mut b = bandit(BanditCfg {
        alpha: 0.01,
        ..cfg(1, 2, BanditPolicy::Linucb)
    });
    learn(&mut b, &[1.0], 0.0, 0);
    for y in [9.0, 11.0, 10.0, 12.0] {
        learn(&mut b, &[1.0], y, 1);
    }
    assert!(b.sigma_hat().is_some());
    let p = b.predict(&[1.0], 1.0);
    assert!(p.pred[3] > p.pred[2], "{:?}", p.pred);
    assert_eq!((p.pred[0], p.pred[1]), (1.0, p.pred[3]));
}

/// Of arms tied at the highest score the first is chosen: two arms never
/// pulled have the same prior score.
#[test]
fn a_tie_between_arms_goes_to_the_first() {
    let mut b = bandit(BanditCfg {
        alpha: 50.0,
        ..cfg(1, 3, BanditPolicy::Linucb)
    });
    for y in [1.0, 2.0, 4.0, 3.0] {
        learn(&mut b, &[1.0], y, 0);
    }
    assert!(b.sigma_hat().is_some());
    let p = b.predict(&[1.0], 1.0);
    assert_eq!(p.pred[3].to_bits(), p.pred[4].to_bits());
    assert!(p.pred[3] > p.pred[2], "{:?}", p.pred);
    assert_eq!(p.pred[0], 1.0);
}

/// The chosen arm of epsilon-greedy is the highest mean with probability
/// `1 - eps + eps / K`, and any other with `eps / K`.
#[test]
fn epsilon_greedy_reports_the_probability_of_its_choice() {
    let mut b = bandit(BanditCfg {
        epsilon: 0.4,
        ..cfg(1, 4, BanditPolicy::EpsilonGreedy)
    });
    let mut seen = [false, false];
    for t in 0..200 {
        let x = [f64::from(t % 5)];
        let p = learn(&mut b, &x, f64::from(t % 7), (t % 4) as usize);
        let means = &p.pred[2..6];
        let best = means.iter().fold(f64::NEG_INFINITY, |m, &s| m.max(s));
        let first_best = means.iter().position(|&s| s == best).unwrap();
        let chosen = p.pred[0] as usize;
        assert_eq!(p.pred[1], means[chosen]);
        let want = if chosen == first_best {
            seen[0] = true;
            0.6 + 0.1
        } else {
            seen[1] = true;
            0.1
        };
        assert!(close(p.pred[6], want), "row {t}: {} {want}", p.pred[6]);
    }
    assert_eq!(seen, [true, true]);
}

// ---- the draws and the width ----

/// Thompson sampling draws `mean + alpha sigma t xi` with `t = u / sqrt(A)`
/// for one standardized feature: `A = ridge + sum u^2` over the arm's rows,
/// `u = x / sqrt(E x^2)`, `xi` the row's own draw, arm by arm.
#[test]
fn a_thompson_score_is_the_posterior_draw() {
    let c = BanditCfg {
        fit_intercept: false,
        alpha: 1.5,
        ..cfg(1, 2, BanditPolicy::Lints)
    };
    let mut b = bandit(c.clone());
    let rows = [(1.0, 2.0, 0), (-2.0, -1.0, 0), (3.0, 5.0, 0), (2.0, 1.0, 1)];
    for &(x, y, arm) in &rows {
        learn(&mut b, &[x], y, arm);
    }
    let scale = (rows.iter().map(|r| r.0 * r.0).sum::<f64>() / 4.0).sqrt();
    let u = 0.7 / scale;
    let sigma = b.sigma_hat().unwrap();
    let xi = normals(&c, b.n_scored(), 2);
    let p = b.predict(&[0.7], 0.0);
    for (arm, xi) in xi.iter().enumerate().take(2) {
        let mine = rows.iter().filter(|r| r.2 == arm);
        let a: f64 = 1.0 + mine.clone().map(|r| (r.0 / scale).powi(2)).sum::<f64>();
        let rhs: f64 = mine.map(|r| r.0 / scale * r.1).sum();
        let want = u * rhs / a + 1.5 * sigma * (u / a.sqrt()) * xi;
        assert!(close(p.pred[2 + arm], want), "arm {arm}: {p:?} {want}");
    }
}

/// Two equal features and a prior far below their information leave the
/// factor's second pivot at its floor, where `||R^-T u||` rounds past
/// `||u|| / sqrt(ridge)`, the most `A >= ridge I` allows: the width is held
/// there, and a Thompson draw is scaled down with it.
fn collinear(policy: BanditPolicy) -> Bandit {
    let mut b = bandit(BanditCfg {
        fit_intercept: false,
        ridge: 1e-20,
        ..cfg(2, 2, policy)
    });
    for (x, y) in [(1.0, 1.0), (-1.0, 1.0), (1.0, 3.0), (-1.0, 1.0)] {
        learn(&mut b, &[x, x], y, 0);
    }
    b
}

#[test]
fn a_width_that_rounds_past_its_bound_is_held_to_it() {
    let b = collinear(BanditPolicy::Linucb);
    let sigma = b.sigma_hat().unwrap();
    let cap = 2.0f64.sqrt() / 1e-20f64.sqrt();
    let p = b.predict(&[1.0, -1.0], 0.0);
    // The rows' mean at this query is 0.5; the unpulled arm's is 0.
    assert!(close(p.pred[2], 0.5 + sigma * cap), "{p:?} {sigma}");
    assert!(close(p.pred[3], sigma * cap), "{p:?} {sigma}");
}

#[test]
fn a_draw_that_rounds_past_the_width_bound_is_scaled_to_it() {
    let b = collinear(BanditPolicy::Lints);
    let sigma = b.sigma_hat().unwrap();
    let root = 1e-20f64.sqrt();
    let cap = 2.0f64.sqrt() / root;
    // R = [[2, 2], [0, sqrt(ridge)]] and u = (1, -1): t = (1/2, -2/sqrt(ridge)).
    let t = [0.5, -2.0 / root];
    let width = t[0].hypot(t[1]);
    assert!(width > 1.4 * cap);
    let xi = normals(b.cfg(), b.n_scored(), 2);
    let want = 0.5 + sigma * (t[0] * xi[0] + t[1] * xi[1]) * (cap / width);
    let p = b.predict(&[1.0, -1.0], 0.0);
    assert!(close(p.pred[2], want), "{p:?} {want}");
}

// ---- the noise scale ----

/// A scale that rounds to 0 is not identified: rewards a hair apart give a
/// residual sum of the smallest subnormal over many degrees of freedom.
#[test]
fn a_noise_scale_that_underflows_is_not_identified() {
    let d = 2.0f64.powi(-536);
    let mut b = bandit(cfg(1, 3, BanditPolicy::Linucb));
    for y in [0.0, d] {
        learn(&mut b, &[5.0], y, 0);
    }
    for _ in 0..10 {
        learn(&mut b, &[5.0], d / 2.0, 1);
    }
    learn(&mut b, &[5.0], d / 2.0, 2);
    // Arm 0's centred sum is d^2/2, the rest 0: not 0 itself.
    assert!(equi(&b).arm_syy[0] > 0.0);
    assert_eq!(b.sigma_hat(), None);
    assert_eq!(b.sigma_hat_and_df_at(1.0), None);
    assert_eq!(b.predict(&[5.0], 1.0).pred[0], 2.0);
}

/// No rows identify no noise scale.
#[test]
fn a_new_bandit_has_no_noise_scale() {
    assert_eq!(bandit(cfg(1, 2, BanditPolicy::Linucb)).sigma_hat(), None);
    let legacy = BanditCfg {
        scale_free: false,
        ..cfg(1, 2, BanditPolicy::Linucb)
    };
    assert_eq!(bandit(legacy).sigma_hat(), None);
}

/// A norm is taken scaled by the largest entry: 0 of zeros, and infinite of
/// an infinite entry, with no overflow of the squares.
#[test]
fn a_norm_is_taken_without_overflow_or_a_zero_divide() {
    assert_eq!(norm(&[0.0, -0.0]), 0.0);
    assert_eq!(norm(&[]), 0.0);
    assert_eq!(norm(&[f64::INFINITY, 1.0]), f64::INFINITY);
    assert!(close(norm(&[3e200, -4e200]), 5e200));
    assert!(close(norm(&[3e-200, -4e-200]), 5e-200));
}

// ---- the coefficients ----

/// With every feature constant, an arm's intercept is the ridge estimate of
/// its mean reward shrunk to the pooled one: `m + n_a / (ridge + n_a)
/// (mean_a - m)`.
#[test]
fn an_arm_with_no_feature_has_the_shrunk_mean_as_its_intercept() {
    let mut b = bandit(BanditCfg {
        ridge: 0.7,
        ..cfg(1, 3, BanditPolicy::EpsilonGreedy)
    });
    let rows = [(10.0, 0), (11.0, 0), (15.0, 0), (20.0, 1), (26.0, 1)];
    for &(y, arm) in &rows {
        learn(&mut b, &[5.0], y, arm);
    }
    let m: f64 = rows.iter().map(|r| r.0).sum::<f64>() / 5.0;
    let coefs = b.coefficients();
    for (arm, n, mean) in [(0, 3.0, 12.0), (1, 2.0, 23.0)] {
        let want = m + n / (0.7 + n) * (mean - m);
        assert!(close(coefs[arm][0], want), "{arm}: {coefs:?} {want}");
        assert_eq!(coefs[arm][1], 0.0);
    }
    // No rows of its own: the pooled mean.
    assert_eq!(coefs[2], vec![equi(&b).reward_mean, 0.0]);
}

/// The coefficients are in raw coordinates: `beta_0 + beta' x` is the mean an
/// arm is scored with, with and without an intercept.
#[test]
fn the_coefficients_give_the_scored_means() {
    for fit_intercept in [true, false] {
        let mut b = bandit(BanditCfg {
            fit_intercept,
            ..cfg(2, 2, BanditPolicy::EpsilonGreedy)
        });
        for t in 0..30 {
            let t_f = f64::from(t);
            let x = [3.0 + (t_f * 0.7).sin(), -5.0 + (t_f * 1.3).cos()];
            let y = 2.0 * x[0] - x[1] + (t_f * 2.9).sin();
            learn(&mut b, &x, y, (t % 2) as usize);
        }
        let q = [2.5, -4.0];
        let p = b.predict(&q, 0.0);
        for (arm, beta) in b.coefficients().iter().enumerate() {
            let mean = if fit_intercept {
                beta[0] + beta[1] * q[0] + beta[2] * q[1]
            } else {
                beta[0] * q[0] + beta[1] * q[1]
            };
            assert!(close(p.pred[2 + arm], mean), "{fit_intercept} {arm}");
        }
    }
}

// ---- forgetting ----

/// A history decayed to nothing is no context: every arm reads the prior,
/// with no pooled mean and no standardized feature.
#[test]
fn a_history_decayed_to_nothing_reads_the_prior() {
    let mut b = bandit(BanditCfg {
        decay: Decay::Halflife(1.0),
        ..cfg(1, 2, BanditPolicy::Linucb)
    });
    for (x, y, arm) in [(1.0, 5.0, 0), (2.0, 8.0, 1), (4.0, 9.0, 0)] {
        learn(&mut b, &[x], y, arm);
    }
    assert_eq!(b.predict(&[3.0], 1e9).pred[2..], [0.0, 0.0]);
}

/// A decayed weight of exactly the smallest normal number is still held,
/// and one below it is forgotten: the arm's sums and the pooled mean go on
/// from the history at the first and start again at the second.
#[test]
fn a_weight_at_the_smallest_normal_is_held_and_one_below_forgotten() {
    let lam = Decay::Lam(0.5);
    assert_eq!(lam.factor(1022.0), f64::MIN_POSITIVE);
    for held in [true, false] {
        let d = if held { 1022.0 } else { 1023.0 };
        let tiny = if held { f64::MIN_POSITIVE } else { 0.0 };
        let c = BanditCfg {
            decay: lam,
            ..cfg(1, 2, BanditPolicy::Linucb)
        };
        // A row with no arm logged decays the pooled moments alone.
        let mut quiet = bandit(c.clone());
        quiet.step(&[3.0], &[Some(10.0), Some(0.0)], 0.0, 1.0);
        quiet.step(&[3.0], &[None, None], d, 1.0);
        let eq = equi(&quiet);
        let pooled = (eq.ctx.n_eff(), eq.reward_mean);
        assert_eq!(pooled, (tiny, if held { 10.0 } else { 0.0 }), "{held}");

        // A row learned across the same gap: the arm's centred sums keep
        // what the old row's weight gives them, `w_old dx^2`.
        let mut b = bandit(c);
        b.step(&[3.0], &[Some(10.0), Some(0.0)], 0.0, 1.0);
        b.step(&[0.0], &[Some(0.0), Some(0.0)], d, 1.0);
        let arm = &b.arms[0];
        assert_eq!(arm.d_info[2], 9.0 * tiny, "{held}");
        assert_eq!(equi(&b).arm_syy[0], 100.0 * tiny, "{held}");
        assert_eq!(equi(&b).reward_mean, 10.0 * tiny, "{held}");
        assert_eq!(equi(&b).ctx.var(0), 9.0 * tiny, "{held}");
    }
}

/// Through the origin, the same edge keeps the arm's raw sums.
#[test]
fn a_raw_sum_at_the_smallest_normal_is_held() {
    let mut b = bandit(BanditCfg {
        decay: Decay::Lam(0.5),
        fit_intercept: false,
        ..cfg(1, 2, BanditPolicy::Linucb)
    });
    b.step(&[3.0], &[Some(10.0), Some(0.0)], 0.0, 1.0);
    b.step(&[0.0], &[Some(0.0), Some(0.0)], 1022.0, 1.0);
    let tiny = f64::MIN_POSITIVE;
    let arm = &b.arms[0];
    assert_eq!((arm.d_info[0], arm.d_rhs[0]), (9.0 * tiny, 30.0 * tiny));
    assert_eq!(equi(&b).arm_syy[0], 100.0 * tiny);
}

/// A row heavier than the history by more than a double's precision leaves
/// the means at the weighted mean, the history's share of it included.
#[test]
fn a_dominating_row_leaves_the_historys_share_in_the_means() {
    let mut b = bandit(cfg(2, 2, BanditPolicy::Linucb));
    learn(&mut b, &[3.0, -4.0], 5.0, 0);
    b.step(&[0.0, 0.0], &[Some(0.0), Some(0.0)], 1.0, 1e30);
    // (1 * 3 + 1e30 * 0) / (1 + 1e30), and the other feature's and the
    // reward's the same.
    let arm = &b.arms[0];
    for (got, want) in [(arm.d_info[1], 3e-30), (arm.d_info[2], -4e-30)] {
        assert!(close(got, want), "{got} {want}");
    }
    assert!(close(arm.d_rhs[0], 5e-30), "{}", arm.d_rhs[0]);
    assert!(
        close(equi(&b).reward_mean, 5e-30),
        "{}",
        equi(&b).reward_mean
    );
}

/// The weight and the learned weight decay by the step's factor before the
/// row's own is added.
#[test]
fn the_weights_decay_each_step() {
    let mut b = bandit(BanditCfg {
        decay: Decay::Halflife(1.0),
        ..cfg(1, 2, BanditPolicy::Linucb)
    });
    learn(&mut b, &[1.0], 1.0, 0);
    b.step(&[1.0], &[None, None], 1.0, 4.0);
    assert_eq!((b.n_eff(), b.learned_weight()), (4.5, 0.5));
    learn(&mut b, &[1.0], 1.0, 1);
    assert_eq!((b.n_eff(), b.learned_weight()), (3.25, 1.25));
}

// ---- cost ----

/// A factor read at a row is read again only once something it was read from
/// has changed: a row that learns nothing, with no decay, leaves every arm's
/// as it was.
#[test]
fn a_factor_is_read_again_only_when_its_arm_has_changed() {
    let reads = || FACTOR_READS.with(std::cell::Cell::get);
    let mut b = bandit(cfg(1, 3, BanditPolicy::Linucb));
    learn(&mut b, &[1.0], 1.0, 0);
    let quiet = |b: &mut Bandit| {
        let before = reads();
        b.step(&[2.0], &[None, None], 1.0, 1.0);
        reads() - before
    };
    assert_eq!(quiet(&mut b), 3);
    assert_eq!(quiet(&mut b), 0);
}

/// The reusable buffers hold a whole row's and factor's lengths once sized,
/// so no later row of the model grows them.
#[test]
fn the_work_buffers_are_sized_for_the_model() {
    let (k, p, arms) = (9, 8, 3);
    let mut w = BanditWork::default();
    w.sized(k, p, arms);
    assert!(w.z.capacity() >= k && w.t.capacity() >= k);
    assert!(w.active.capacity() >= p && w.inv_s.capacity() >= p);
    assert!(w.arm_delta.capacity() >= p && w.dx.len() == p);
    assert_eq!(w.factors.len(), arms);
    for f in &w.factors {
        assert!(f.r.capacity() >= packed_len(k) && f.u.capacity() >= k);
    }
}

// ---- a restored state ----

/// The pooled mean, its correction and each arm's weight are held to numbers
/// a fit can have, each on its own.
#[test]
fn a_restored_pooled_state_is_held_to_each_bound() {
    let mut b = bandit(cfg(1, 2, BanditPolicy::Linucb));
    learn(&mut b, &[1.0], 1.0, 0);
    assert!(Bandit::restore(&b.state()).is_ok());
    let refused = |f: &dyn Fn(&mut EquiState)| {
        let mut bad = b.clone();
        f(bad.equi.as_mut().unwrap());
        assert!(Bandit::restore(&bad.state()).is_err());
    };
    for x in [f64::NAN, f64::INFINITY] {
        refused(&|eq| eq.reward_mean = x);
        refused(&|eq| eq.reward_mean_lo = x);
        refused(&|eq| eq.arm_w[1] = x);
    }
    refused(&|eq| eq.arm_w[1] = -1.0);
}
