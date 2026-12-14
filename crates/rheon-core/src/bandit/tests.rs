use super::*;
use crate::oracle;

fn cfg(policy: BanditPolicy) -> BanditCfg {
    BanditCfg {
        n_features: 3,
        n_arms: 4,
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
        scale_free: false,
        confidence: None,
    }
}

fn row(t: usize) -> [f64; 3] {
    [
        ((t * 3 + 1) % 11) as f64 * 0.2 - 1.0,
        ((t * 7 + 2) % 13) as f64 * 0.15 - 0.8,
        ((t * 5 + 3) % 17) as f64 * 0.1 - 0.5,
    ]
}

/// The explicit form, by faer's LU: `A_a = ridge I + sum lam^(t - s) w z z'`
/// with the prior never decayed, the row read at its own step's decay.
struct Explicit {
    k: usize,
    ridge: f64,
    gram: Vec<Vec<f64>>,
    rhs: Vec<Vec<f64>>,
}

impl Explicit {
    fn new(arms: usize, k: usize, ridge: f64) -> Self {
        Self {
            k,
            ridge,
            gram: vec![vec![0.0; k * k]; arms],
            rhs: vec![vec![0.0; k]; arms],
        }
    }

    fn decay(&mut self, lam: f64) {
        for g in &mut self.gram {
            g.iter_mut().for_each(|v| *v *= lam);
        }
        for r in &mut self.rhs {
            r.iter_mut().for_each(|v| *v *= lam);
        }
    }

    /// `(mean, width)` of arm `a` at `z`, with `lam` of the row's own decay.
    fn read(&self, a: usize, z: &[f64], lam: f64) -> (f64, f64) {
        let k = self.k;
        let mut gram: Vec<f64> = self.gram[a].iter().map(|v| v * lam).collect();
        for i in 0..k {
            gram[i * k + i] += self.ridge;
        }
        let rhs: Vec<f64> = self.rhs[a].iter().map(|v| v * lam).collect();
        let beta = oracle::solve(&gram, &rhs);
        let mean: f64 = z.iter().zip(&beta).map(|(p, q)| p * q).sum();
        (mean, oracle::quad_form(&gram, z).sqrt())
    }

    fn learn(&mut self, a: usize, z: &[f64], w: f64, y: f64) {
        let k = self.k;
        for i in 0..k {
            self.rhs[a][i] += w * y * z[i];
            for j in 0..k {
                self.gram[a][i * k + j] += w * z[i] * z[j];
            }
        }
    }
}

fn close(got: f64, want: f64, tol: f64) -> bool {
    (got - want).abs() <= tol * want.abs().max(1.0)
}

/// LinUCB's and the greedy means against the explicit inverse under a
/// finite half-life, unequal weights and uneven clock steps, every arm
/// read at the row's own decay.
#[test]
fn linucb_and_greedy_match_the_explicit_inverse_under_decay_and_weights() {
    for policy in [BanditPolicy::Linucb, BanditPolicy::EpsilonGreedy] {
        let mut b = Bandit::new(BanditCfg {
            decay: Decay::Halflife(12.0),
            ridge: 0.7,
            ..cfg(policy)
        })
        .unwrap();
        let mut ex = Explicit::new(4, 4, 0.7);
        for t in 0..160 {
            let x = row(t);
            let z = [1.0, x[0], x[1], x[2]];
            // Arm 3 learns only in the first 40 rows, so it is read long
            // after its last pull.
            let arm = if t < 40 { t % 4 } else { t % 3 };
            let y = 0.5 * (arm as f64 + 1.0) + (arm as f64 - 1.5) * x[0] + 0.3 * x[1];
            let w = [0.5, 1.0, 2.5, 0.25][t % 4];
            let d = if t == 0 { 0.0 } else { [1.0, 0.5, 3.0][t % 3] };
            let lam = Decay::Halflife(12.0).factor(d);
            let step = b.step(&x, &[Some(y), Some(arm as f64)], d, w);
            for a in 0..4 {
                let (mean, width) = ex.read(a, &z, lam);
                let want = if policy == BanditPolicy::Linucb {
                    mean + width
                } else {
                    mean
                };
                assert!(
                    close(step.pred[2 + a], want, 1e-11),
                    "{policy:?} t={t} arm {a}: got {} want {want}",
                    step.pred[2 + a]
                );
            }
            ex.decay(lam);
            ex.learn(arm, &z, w, y);
        }
    }
}

/// The Thompson draw's spread is the posterior's: the `t = R^-T z` the
/// normals multiply has squared norm `z' A^-1 z`, at any decay.
#[test]
fn lints_draws_have_the_posterior_covariance() {
    let mut b = Bandit::new(BanditCfg {
        decay: Decay::Halflife(9.0),
        ..cfg(BanditPolicy::Lints)
    })
    .unwrap();
    let mut ex = Explicit::new(4, 4, 1.0);
    for t in 0..60 {
        let x = row(t);
        let z = [1.0, x[0], x[1], x[2]];
        let arm = t % 4;
        let y = 1.0 + x[0] * (arm as f64) - 0.5 * x[1];
        b.step(&x, &[Some(y), Some(arm as f64)], 1.0, 1.0);
        ex.decay(Decay::Halflife(9.0).factor(1.0));
        ex.learn(arm, &z, 1.0, y);
    }
    let z = [1.0, 0.5, -0.3, 0.2];
    for g_extra in [1.0, 0.3, 1e-9] {
        for (a, st) in b.arms.iter().enumerate() {
            let mut f = Factor::default();
            f.read(4, 1.0, st.g * g_extra, st);
            let mut t = z.to_vec();
            forward(4, &f.r, &mut t);
            let var: f64 = t.iter().map(|t| t * t).sum();
            let (_, width) = ex.read(a, &z, g_extra);
            assert!(
                close(var, width * width, 1e-11),
                "arm {a}: {var} vs {}",
                width * width
            );
        }
    }
    let p1 = b.predict(&[0.5, -0.3, 0.2], 1.0);
    assert_eq!(p1, b.predict(&[0.5, -0.3, 0.2], 1.0));
    assert!(p1.pred.iter().all(|v| v.is_finite()));
}

/// The largest standardized deviation of LinTS's draws of `beta~_a` from
/// `N(beta, sigma)` for each arm: `draws[a]` holds `N` draws of the
/// arm's coefficients, `beta[a]` and `sigma[a]` (row-major) the posterior's
/// mean and covariance. Each sample mean is held to `sqrt(sigma_jj / N)`,
/// each sample covariance to its own standard error `sqrt((sigma_ii
/// sigma_jj + sigma_ij^2) / N)`, and each pair of arms' first coefficients,
/// independent, to `sqrt(sigma_a sigma_b / N)`.
fn draw_deviation(draws: &[Vec<Vec<f64>>], beta: &[Vec<f64>], sigma: &[Vec<f64>]) -> f64 {
    let n = draws[0].len() as f64;
    let k = beta[0].len();
    let mut worst = 0.0_f64;
    let means: Vec<Vec<f64>> = draws
        .iter()
        .map(|d| {
            (0..k)
                .map(|j| d.iter().map(|v| v[j]).sum::<f64>() / n)
                .collect()
        })
        .collect();
    for (a, d) in draws.iter().enumerate() {
        let (m, b, c) = (&means[a], &beta[a], &sigma[a]);
        for j in 0..k {
            worst = worst.max((m[j] - b[j]).abs() / (c[j * k + j] / n).sqrt());
            for i in 0..=j {
                let s = d.iter().map(|v| (v[i] - m[i]) * (v[j] - m[j])).sum::<f64>() / (n - 1.0);
                let se = ((c[i * k + i] * c[j * k + j] + c[i * k + j].powi(2)) / n).sqrt();
                worst = worst.max((s - c[i * k + j]).abs() / se);
            }
        }
    }
    for a in 0..draws.len() {
        for b in 0..a {
            let s = draws[a]
                .iter()
                .zip(&draws[b])
                .map(|(x, y)| (x[0] - means[a][0]) * (y[0] - means[b][0]))
                .sum::<f64>()
                / (n - 1.0);
            worst = worst.max(s.abs() / (sigma[a][0] * sigma[b][0] / n).sqrt());
        }
    }
    worst
}

/// LinTS draws `beta~_a ~ N(beta_a, alpha^2 A_a^-1)`, independent across
/// arms: read one decision's draw of every arm's coefficients at the unit
/// vectors (one draw index, so one `eps`, for all three reads), over
/// 40,000 decisions, their sample means and covariances match the
/// posterior's from faer's LU within 4.5 standard errors. Both sides: the
/// same draws are rejected against the posterior at a decay half of the
/// arm's, and against an `alpha` 5% off.
#[test]
fn lints_draws_follow_the_posterior() {
    let (k, arms, alpha, ridge) = (3usize, 3usize, 1.3, 0.8);
    let mut b = Bandit::new(BanditCfg {
        n_features: k,
        n_arms: arms,
        fit_intercept: false,
        decay: Decay::Halflife(9.0),
        alpha,
        ridge,
        ..cfg(BanditPolicy::Lints)
    })
    .unwrap();
    for t in 0..50 {
        let x = row(t);
        // Arm 2 learns only early, so its `g` is well below 1.
        let arm = if t < 20 { t % 3 } else { t % 2 };
        let y = 1.0 + x[0] * (arm as f64) - 0.5 * x[1];
        b.step(&x, &[Some(y), Some(arm as f64)], 1.0, 1.0);
    }
    let posterior = |g_scale: f64, alpha: f64| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        b.arms
            .iter()
            .map(|st| {
                let (a, rhs) = dense_system(k, ridge, st.g * g_scale, st);
                let inv = oracle::inverse(&a);
                (
                    oracle::solve(&a, &rhs),
                    inv.iter().map(|v| alpha * alpha * v).collect(),
                )
            })
            .unzip()
    };
    let n = 40_000u64;
    let mut draws = vec![Vec::with_capacity(n as usize); arms];
    for i in 0..n {
        let reads: Vec<Vec<f64>> = (0..k)
            .map(|j| {
                let mut e = vec![0.0; k];
                e[j] = 1.0;
                b.predict_ahead(&e, 0.0, i).pred
            })
            .collect();
        for (a, d) in draws.iter_mut().enumerate() {
            d.push((0..k).map(|j| reads[j][2 + a]).collect::<Vec<f64>>());
        }
    }
    let (beta, sigma) = posterior(1.0, alpha);
    let worst = draw_deviation(&draws, &beta, &sigma);
    assert!(worst < 4.5, "the draws are {worst} standard errors off");
    let (beta, sigma) = posterior(0.5, alpha);
    let wrong_decay = draw_deviation(&draws, &beta, &sigma);
    assert!(wrong_decay > 4.5, "a half decay passes: {wrong_decay}");
    let (beta, sigma) = posterior(1.0, alpha * 1.05);
    let wrong_alpha = draw_deviation(&draws, &beta, &sigma);
    assert!(wrong_alpha > 4.5, "alpha 5% off passes: {wrong_alpha}");
    eprintln!("deviation {worst:.2}, half decay {wrong_decay:.1}, alpha 5% off {wrong_alpha:.1}");
}

/// An arm's `A = ridge I + g D` at `g`, dense and row-major, formed with
/// the model's own roundings (`g * D_ij`, then `ridge` on the diagonal), and
/// `b = g d`.
fn dense_system(k: usize, ridge: f64, g: f64, arm: &ArmState) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0; k * k];
    for i in 0..k {
        for j in i..k {
            let v = g * arm.d_info[base(k, i) + j];
            a[i * k + j] = v;
            a[j * k + i] = v;
        }
        a[i * k + i] += ridge;
    }
    (a, arm.d_rhs.iter().map(|v| g * v).collect())
}

/// The factor's reads against faer's LU, within the bound Cholesky's
/// backward error gives (Higham, Theorem 10.4: the factor and the two
/// triangular solves are `R̃'R̃ = A + ΔA`, `|ΔA| ≤ γ_{3k+1}|R'||R|`), so
/// `z'A^-1 b` is off by at most `|A^-1 z|' |ΔA| |A^-1 b|` to first order
/// and the final sum's own rounding, and the oracle by its residual's.
/// Several sizes, decays, ranks and scales, `D` near singular among them.
#[test]
fn the_factor_reads_the_oracles_inverse_within_choleskys_bound() {
    let mut s = 17u64;
    let mut u = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let mut cases = 0;
    for k in [1usize, 2, 4, 8, 21] {
        for rows in [1usize, k / 2 + 1, 3 * k] {
            for scale in [1e-3, 1.0, 1e4] {
                let mut arm = ArmState::new(k);
                for _ in 0..rows {
                    let z: Vec<f64> = (0..k).map(|_| u() * scale).collect();
                    arm.g = 0.97;
                    arm.fold(k, &z, 0.5 + u() + 0.5, u() * 3.0);
                }
                for (g, ridge) in [(1.0, 1.0), (0.3, 0.7), (1e-9, 2.0)] {
                    let mut f = Factor::default();
                    f.read(k, ridge, g, &arm);
                    let (a, b) = dense_system(k, ridge, g, &arm);
                    let e = oracle::cholesky_backward(&a);
                    let z: Vec<f64> = (0..k).map(|_| u()).collect();
                    let mut t = z.clone();
                    forward(k, &f.r, &mut t);
                    let mean: f64 = t.iter().zip(&f.u).map(|(x, y)| x * y).sum();
                    let width = norm(&t);
                    // The oracle's mean and quadratic form, with their own errors.
                    let x = oracle::solve(&a, &b);
                    let x_err = oracle::solve_error(&a, &b, &x);
                    let want_mean: f64 = z.iter().zip(&x).map(|(p, q)| p * q).sum();
                    let oracle_mean_err =
                        z.iter().zip(&x_err).map(|(p, q)| p.abs() * q).sum::<f64>()
                            + oracle::dot_error(z.iter().copied().zip(x.iter().copied()));
                    let az = oracle::solve(&a, &z);
                    let model_mean_err = oracle::abs_form(&az, &e, &x) * oracle::up(4 * k)
                        + oracle::dot_error(t.iter().copied().zip(f.u.iter().copied()));
                    oracle::assert_within(
                        mean,
                        want_mean,
                        model_mean_err + oracle_mean_err,
                        format!("mean k {k} rows {rows} scale {scale} g {g}"),
                    );
                    let want_q = oracle::quad_form(&a, &z);
                    let q_err = oracle::quad_error(&a, &z, &e)
                        + oracle::quad_form_error(&a, &z)
                        + oracle::gamma(2 * k + 4) * want_q;
                    oracle::assert_within(
                        width * width,
                        want_q,
                        q_err,
                        format!("width k {k} rows {rows} scale {scale} g {g}"),
                    );
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 5 * 3 * 3 * 3);
}

/// A Schur complement of `A` is at least `ridge`: where `g D` is past
/// `ridge` by more than the doubles' precision, the rounded pivot of a
/// direction `D` does not touch reads `ridge`, not 0 or a negative, and the
/// reads stay finite. (Past `1/eps` of conditioning no double factor reads
/// such a direction to a digit, so the test holds finiteness, not a value.)
#[test]
fn a_pivot_below_the_ridge_reads_the_ridge() {
    let k = 3;
    let mut arm = ArmState::new(k);
    // Rank one along (1, 1, 1) at 1e20: the other two directions hold the
    // prior alone, their pivots the difference of two numbers near 1e20.
    arm.fold(k, &[1.0, 1.0, 1.0], 1e20, 1.0);
    let mut f = Factor::default();
    f.read(k, 1.0, 1.0, &arm);
    let mut unclamped = 0;
    let mut r = arm.d_info.clone();
    for i in 0..k {
        r[base(k, i) + i] += 1.0;
    }
    // The same elimination without the clamp, to show it binds here.
    for i in 0..k {
        let di = base(k, i);
        let piv = r[di + i];
        if piv <= 0.0 {
            unclamped += 1;
        }
        let rii = piv.sqrt();
        r[di + i] = rii;
        for x in &mut r[di + i + 1..di + k] {
            *x /= rii;
        }
        for j in i + 1..k {
            let (head, tail) = r.split_at_mut(base(k, j) + j);
            let rij = head[di + j];
            for (x, &y) in tail[..k - j].iter_mut().zip(&head[di + j..di + k]) {
                *x -= rij * y;
            }
        }
    }
    // Without it a pivot is 0 or below: its square root NaN, or a division
    // by 0.
    assert!(unclamped > 0, "the case does not reach the clamp");
    assert!(f.r.iter().chain(&f.u).all(|v| v.is_finite()), "{:?}", f.r);
    let z = [1.0, -1.0, 0.0];
    let mut t = z.to_vec();
    forward(k, &f.r, &mut t);
    assert!(norm(&t).is_finite(), "{t:?}");
    // The width read past `||z|| / sqrt(ridge)` there (sqrt 5 against the
    // exact sqrt 2); the score holds it to that bound, which `A >= ridge I`
    // gives.
    assert!(norm(&t) > 2f64.sqrt() * 1.01, "{t:?}");
    let mut b = Bandit::new(BanditCfg {
        n_features: 3,
        fit_intercept: false,
        ..cfg(BanditPolicy::Linucb)
    })
    .unwrap();
    b.arms[0] = arm;
    for (alpha, policy) in [(1.0, BanditPolicy::Linucb), (0.0, BanditPolicy::Linucb)] {
        b.cfg.alpha = alpha;
        b.cfg.policy = policy;
        let pred = b.predict(&z, 0.0).pred;
        assert!(pred.iter().all(|v| v.is_finite()), "{pred:?}");
    }
    let mut means = b.clone();
    means.cfg.alpha = 0.0;
    b.cfg.alpha = 1.0;
    let width = b.predict(&z, 0.0).pred[2] - means.predict(&z, 0.0).pred[2];
    assert!(width <= 2f64.sqrt() * (1.0 + 1e-12), "{width}");
}

/// An arm no longer logged returns to its prior as its data decays: its
/// width never passes `||z|| / sqrt(ridge)` and its mean goes to the prior
/// mean 0, so it is never null, and after 3,000 half-lives it reads as a
/// fresh arm. The logged better arm is recommended over it (the forgotten
/// arm's bonus is bounded where it grew without bound when the prior
/// decayed with the data).
#[test]
fn an_arm_no_longer_logged_returns_to_its_prior() {
    let mut b = Bandit::new(BanditCfg {
        n_features: 1,
        n_arms: 2,
        fit_intercept: true,
        decay: Decay::Halflife(25.0),
        ..cfg(BanditPolicy::Linucb)
    })
    .unwrap();
    let fresh = Bandit::new(b.cfg.clone()).unwrap();
    let mut s = 3u64;
    let mut noise = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.2
    };
    let mut recommended_b = 0;
    for t in 0..80_000 {
        let x = [0.0];
        // Arm 0 pays 1.0, arm 1 0.5; arm 1 is logged only in the first 200.
        let arm = if t < 200 { t % 2 } else { 0 };
        let y = [1.0, 0.5][arm] + noise();
        let st = b.step(&x, &[Some(y), Some(arm as f64)], 1.0, 1.0);
        assert!(
            st.pred.iter().all(|v| v.is_finite()),
            "row {t}: {:?}",
            st.pred
        );
        // width of the intercept-only z is at most 1 / sqrt(ridge) = 1.
        assert!(st.pred[3] <= 1.0 + 1e-12 + 0.6, "row {t}: {}", st.pred[3]);
        if t >= 300 && st.pred[0] == 1.0 {
            recommended_b += 1;
        }
    }
    assert!(
        recommended_b == 0,
        "arm 1 recommended on {recommended_b} rows"
    );
    let x = [-40.0];
    let got = b.predict(&x, 1.0);
    let want = fresh.predict(&x, 1.0);
    assert_eq!(got.pred[3], want.pred[3], "arm 1 after 3,000 half-lives");
    // One gap past the underflow returns every arm to the prior: after it,
    // the model reads as a fresh one that learned the one row since.
    let mut c = b.clone();
    let mut d = fresh.clone();
    c.step(&[2.0], &[Some(1.0), Some(0.0)], 1075.0 * 25.0, 1.0);
    d.step(&[2.0], &[Some(1.0), Some(0.0)], 0.0, 1.0);
    let (got, want) = (c.predict(&[-40.0], 1.0), d.predict(&[-40.0], 1.0));
    for (g, w) in got.pred.iter().zip(&want.pred) {
        assert!(close(*g, *w, 1e-12), "{:?} vs {:?}", got.pred, want.pred);
    }
    // The direction the one row did not touch is as wide as the prior says.
    assert!(got.pred[2] > 10.0, "{:?}", got.pred);
}

/// Every decision of positive weight draws afresh: a `predict` batch, a run
/// of rows whose reward is null, explore at rate `epsilon`, and `p_arm` is
/// each row's probability.
#[test]
fn epsilon_greedy_explores_per_decision() {
    let mut b = Bandit::new(cfg(BanditPolicy::EpsilonGreedy)).unwrap();
    for t in 0..30 {
        let x = [1.0, 0.5, -0.2];
        let arm = t % 4;
        let y = if arm == 2 { 10.0 } else { 0.0 };
        b.step(&x, &[Some(y), Some(arm as f64)], 1.0, 1.0);
    }
    let x = [1.0, 0.5, -0.2];
    let n = 10_000u64;
    let explored = (0..n)
        .filter(|&i| b.predict_ahead(&x, 1.0, i).pred[0] != 2.0)
        .count() as f64;
    // Non-greedy arm with probability epsilon (K - 1) / K = 0.075.
    let sd = (n as f64 * 0.075 * 0.925).sqrt();
    assert!(
        (explored - 750.0).abs() < 5.0 * sd,
        "predict batch explored {explored}"
    );
    let mut run = b.clone();
    let mut explored = 0.0;
    for _ in 0..n {
        let st = run.step(&x, &[None, None], 1.0, 1.0);
        explored += f64::from(st.pred[0] != 2.0);
    }
    assert!(
        (explored - 750.0).abs() < 5.0 * sd,
        "null-reward run explored {explored}"
    );
    // A batch's rows are the steps' rows, row for row.
    let mut stepped = b.clone();
    for i in 0..50 {
        let p = b.predict_ahead(&x, 1.0, i);
        let s = stepped.step(&x, &[None, None], 1.0, 1.0);
        assert_eq!(p.pred, s.pred, "row {i}");
    }
}

/// A zero-weight row is scored with the next row's draws and leaves the
/// state as it was where nothing decays.
#[test]
fn a_zero_weight_row_shares_the_next_rows_draws() {
    let mut b = Bandit::new(cfg(BanditPolicy::EpsilonGreedy)).unwrap();
    for t in 0..30 {
        let arm = t % 4;
        b.step(
            &[1.0, 0.5, -0.2],
            &[Some(f64::from(arm == 2)), Some(arm as f64)],
            1.0,
            1.0,
        );
    }
    let before = b.state();
    let s0 = b.step(&[1.0, 0.5, -0.2], &[Some(99.0), Some(0.0)], 1.0, 0.0);
    assert_eq!(b.state(), before);
    assert_eq!(b.n_scored(), 30);
    assert_eq!(s0, b.predict(&[1.0, 0.5, -0.2], 1.0));
    let s1 = b.step(&[1.0, 0.5, -0.2], &[None, None], 1.0, 1.0);
    assert_eq!(s0.pred, s1.pred);
    let prob = s0.pred[2 + 4];
    assert!(
        prob == 0.9 + 0.1 / 4.0 || prob == 0.1 / 4.0,
        "unexpected prob {prob}"
    );
}

/// `min_weight` reads the weight of the rows that taught an arm; rows that
/// taught nothing move `weight_sum` only.
#[test]
fn min_weight_reads_the_learned_weight() {
    let mut b = Bandit::new(BanditCfg {
        min_weight: 10.0,
        ..cfg(BanditPolicy::Linucb)
    })
    .unwrap();
    for t in 0..1000 {
        let st = b.step(&row(t), &[None, Some(0.0)], 1.0, 1.0);
        assert!(st.pred.iter().all(|v| v.is_nan()), "row {t}");
        assert_eq!(st.n_eff, t as f64);
    }
    for t in 0..12 {
        let st = b.step(&row(t), &[Some(1.0), Some((t % 4) as f64)], 1.0, 1.0);
        assert_eq!(st.pred[0].is_nan(), t < 10, "learned row {t}");
        assert_eq!(st.n_eff, 1000.0 + t as f64);
    }
    assert_eq!(b.learned_weight(), 12.0);
}

/// A clock gap widens the row's own exploration: the bonus is read at the
/// information decayed over the row's step.
#[test]
fn a_gap_widens_the_rows_own_bonus() {
    let mut b = Bandit::new(BanditCfg {
        decay: Decay::Halflife(5.0),
        ..cfg(BanditPolicy::Linucb)
    })
    .unwrap();
    for t in 0..40 {
        b.step(&row(t), &[Some(1.0), Some((t % 4) as f64)], 1.0, 1.0);
    }
    let mut means = b.clone();
    means.cfg.alpha = 0.0;
    let bonus = |d: f64, a: usize| {
        b.predict(&row(3), d).pred[2 + a] - means.predict(&row(3), d).pred[2 + a]
    };
    for a in 0..4 {
        assert!(
            bonus(50.0, a) > bonus(5.0, a) && bonus(5.0, a) > bonus(1.0, a),
            "arm {a}: {} {} {}",
            bonus(1.0, a),
            bonus(5.0, a),
            bonus(50.0, a)
        );
    }
    let far = b.predict(&row(3), 50.0);
    let mut stepped = b.clone();
    assert_eq!(
        stepped.step(&row(3), &[None, None], 50.0, 1.0).pred,
        far.pred
    );
}

#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let mut b = Bandit::new(cfg(BanditPolicy::Linucb)).unwrap();
    b.step(&[1.0, 2.0, 3.0], &[Some(1.0), Some(0.0)], 1.0, 1.0);
    assert_eq!(Bandit::restore(&b.state()).unwrap(), b);

    let mut bad = b.clone();
    bad.arms.pop();
    assert!(Bandit::restore(&bad.state()).is_err());

    let mut bad = b.clone();
    bad.arms[0].d_info.pop();
    assert!(Bandit::restore(&bad.state()).is_err());

    let mut bad = b.clone();
    bad.arms[0].d_info[0] = -1.0;
    assert!(Bandit::restore(&bad.state()).is_err());

    let mut bad = b.clone();
    bad.arms[0].g = 1.5;
    assert!(Bandit::restore(&bad.state()).is_err());

    let mut bad = b.clone();
    bad.arms[1].d_rhs[0] = f64::NAN;
    assert!(Bandit::restore(&bad.state()).is_err());

    let mut bad = b.clone();
    bad.w_learned = -1.0;
    assert!(Bandit::restore(&bad.state()).is_err());
}

/// The bytes held count every part: the state and each arm's factor.
#[test]
fn the_bytes_held_count_every_part() {
    let mut b = Bandit::new(cfg(BanditPolicy::Linucb)).unwrap();
    b.step(&row(0), &[Some(1.0), Some(0.0)], 1.0, 1.0);
    let k = 4u64;
    let per_arm = 8 * 2 * (k * (k + 1) / 2 + k + 1);
    assert_eq!(b.cfg.state_bytes(), 4 * per_arm + 24);
    let held: usize = b
        .arms
        .iter()
        .zip(&b.work.factors)
        .map(|(a, f)| 8 * (a.d_info.len() + a.d_rhs.len() + 1 + f.r.len() + f.u.len() + 1))
        .sum();
    assert_eq!(held as u64 + 24, b.cfg.state_bytes());
}
