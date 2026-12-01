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

/// The Thompson draw's spread is the posterior's: the whitened projection
/// the normals multiply has squared norm `z' A^-1 z`, at any decay.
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
    let mut p = vec![0.0; 4];
    for g_extra in [1.0, 0.3, 1e-9] {
        for (a, st) in b.arms.iter().enumerate() {
            let g = st.g * g_extra;
            st.project(4, &z, &mut p);
            st.whiten(g, 1.0, &mut p);
            let var: f64 = p.iter().map(|t| t * t).sum();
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

/// The eigendecomposition reads `D` back, against faer's eigenvalues.
#[test]
fn the_eigendecomposition_reconstructs_the_information() {
    let k = 5;
    let mut arm = ArmState::new(k);
    let mut scratch = Vec::new();
    let mut dense = vec![0.0; k * k];
    for t in 0..7 {
        let z: Vec<f64> = (0..k)
            .map(|i| ((t * 7 + i * 3) % 11) as f64 - 5.0)
            .collect();
        arm.g = 0.9;
        arm.fold(k, &z, 1.0 + t as f64, 1.0, &mut scratch);
        for v in &mut dense {
            *v *= 0.9;
        }
        for i in 0..k {
            for j in 0..k {
                dense[i * k + j] += (1.0 + t as f64) * z[i] * z[j];
            }
        }
    }
    let scale = dense.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for i in 0..k {
        for j in 0..k {
            let r: f64 = (0..k)
                .map(|m| arm.eig.v[m * k + i] * arm.eig.e[m] * arm.eig.v[m * k + j])
                .sum();
            assert!(
                (r - dense[i * k + j]).abs() <= 1e-13 * scale,
                "({i},{j}) {r}"
            );
            let o: f64 = (0..k)
                .map(|m| arm.eig.v[i * k + m] * arm.eig.v[j * k + m])
                .sum();
            assert!((o - f64::from(u8::from(i == j))).abs() <= 1e-14);
        }
    }
    let (want, _) = oracle::sym_eigen(&dense);
    let mut got = arm.eig.e.clone();
    got.sort_by(f64::total_cmp);
    for (g, w) in got.iter().zip(&want) {
        assert!(
            (g - w.max(0.0)).abs() <= 1e-13 * scale,
            "{got:?} vs {want:?}"
        );
    }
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

/// The bytes held count every part: the state and the decomposition.
#[test]
fn the_bytes_held_count_every_part() {
    let b = Bandit::new(cfg(BanditPolicy::Linucb)).unwrap();
    let k = 4u64;
    let per_arm = 8 * (k * (k + 1) / 2 + k + 1 + k + k * k + k);
    assert_eq!(b.cfg.state_bytes(), 4 * per_arm + 24);
    let held: usize = b
        .arms
        .iter()
        .map(|a| {
            8 * (a.d_info.len() + a.d_rhs.len() + 1 + a.eig.e.len() + a.eig.v.len() + a.eig.c.len())
        })
        .sum();
    assert_eq!(held as u64 + 24, b.cfg.state_bytes());
}

/// Nanoseconds a row at `k` features, every row learned on one of four
/// arms, for the review's cost (run by hand, release:
/// `cargo test -p rheon-core --release --lib bandit_ns_a_row -- --ignored --nocapture`).
#[test]
#[ignore = "a timing, run by hand"]
fn bandit_ns_a_row() {
    for k in [3usize, 20] {
        let mut b = Bandit::new(BanditCfg {
            n_features: k,
            n_arms: 4,
            ..cfg(BanditPolicy::Linucb)
        })
        .unwrap();
        let mut s = 7u64;
        let mut lcg = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let rows: Vec<(Vec<f64>, Vec<Option<f64>>)> = (0..20_000)
            .map(|i| {
                let x: Vec<f64> = (0..k).map(|_| lcg()).collect();
                (x, vec![Some(lcg()), Some((i % 4) as f64)])
            })
            .collect();
        let t = std::time::Instant::now();
        let mut acc = 0.0;
        for (x, y) in &rows {
            acc += b.step(x, y, 1.0, 1.0).pred[0];
        }
        let ns = t.elapsed().as_nanos() as f64 / rows.len() as f64;
        println!("k = {}: {ns:.0} ns a row ({acc})", k + 1);
    }
}

/// The eigendecomposition as it was written before review 584 M7b, `a` held
/// row-major and read down its columns: the reference the transposed form
/// is held to, bit for bit.
#[allow(clippy::needless_range_loop)]
fn symmetric_eigen_strided(k: usize, packed: &[f64], a: &mut Vec<f64>, out: &mut Eigen) {
    a.clear();
    a.resize(k * k + k, 0.0);
    let (a, e) = a.split_at_mut(k * k);
    out.v.clear();
    out.v.resize(k * k, 0.0);
    out.e.clear();
    out.e.resize(k, 0.0);
    if k == 0 {
        return;
    }
    for i in 0..k {
        for j in i..k {
            let x = packed[base(k, i) + j];
            a[i * k + j] = x;
            a[j * k + i] = x;
        }
    }
    let d = &mut out.e;
    // tred2: Householder reduction to tridiagonal form, accumulated in `a`.
    for j in 0..k {
        d[j] = a[(k - 1) * k + j];
    }
    for i in (1..k).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for dk in &d[..i] {
            scale += dk.abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = a[(i - 1) * k + j];
                a[i * k + j] = 0.0;
                a[j * k + i] = 0.0;
            }
        } else {
            for dk in &mut d[..i] {
                *dk /= scale;
                h += *dk * *dk;
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            e[..i].fill(0.0);
            for j in 0..i {
                f = d[j];
                a[j * k + i] = f;
                g = e[j] + a[j * k + j] * f;
                for m in (j + 1)..i {
                    g += a[m * k + j] * d[m];
                    e[m] += a[m * k + j] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for m in j..i {
                    a[m * k + j] -= f * e[m] + g * d[m];
                }
                d[j] = a[(i - 1) * k + j];
                a[i * k + j] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..k - 1 {
        a[(k - 1) * k + i] = a[i * k + i];
        a[i * k + i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for m in 0..=i {
                d[m] = a[m * k + i + 1] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for m in 0..=i {
                    g += a[m * k + i + 1] * a[m * k + j];
                }
                for m in 0..=i {
                    a[m * k + j] -= g * d[m];
                }
            }
        }
        for m in 0..=i {
            a[m * k + i + 1] = 0.0;
        }
    }
    for j in 0..k {
        d[j] = a[(k - 1) * k + j];
        a[(k - 1) * k + j] = 0.0;
    }
    a[(k - 1) * k + k - 1] = 1.0;
    e[0] = 0.0;
    // The eigenvectors as columns, each contiguous, for the QL rotations.
    for r in 0..k {
        for c in 0..k {
            out.v[c * k + r] = a[r * k + c];
        }
    }
    let v = &mut out.v;
    // tql2: the implicit QL iteration on the tridiagonal (d, e).
    for i in 1..k {
        e[i - 1] = e[i];
    }
    e[k - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1 = 0.0_f64;
    let eps = f64::EPSILON;
    for l in 0..k {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < k - 1 && e[m].abs() > eps * tst1 {
            m += 1;
        }
        if m > l {
            for _ in 0..MAX_QL_ITERATIONS {
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = pythag(p, 1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for di in &mut d[l + 2..] {
                    *di -= h;
                }
                f += h;
                p = d[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = pythag(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    let (lo, hi) = v.split_at_mut((i + 1) * k);
                    let (vi, vi1) = (&mut lo[i * k..], &mut hi[..k]);
                    for (x, y) in vi.iter_mut().zip(vi1.iter_mut()) {
                        let hy = *y;
                        *y = s * *x + c * hy;
                        *x = c * *x - s * hy;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    for x in d.iter_mut() {
        // `D` is positive semidefinite: a negative eigenvalue is rounding.
        *x = x.max(0.0);
    }
}

/// The transposed form reads the same bits as the strided one it replaced
/// (review 584 M7b: the same operations in the same order, on contiguous
/// slices), on random positive semidefinite matrices at several sizes and
/// on rank-deficient ones.
#[test]
fn the_transposed_eigendecomposition_is_the_strided_one_to_the_bit() {
    let mut s = 11u64;
    let mut u = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    for k in [1usize, 2, 3, 4, 7, 12, 21, 33] {
        for rank in [k, k / 2] {
            let mut packed = vec![0.0; k * (k + 1) / 2];
            for _ in 0..rank.max(1) {
                let z: Vec<f64> = (0..k).map(|_| u()).collect();
                for i in 0..k {
                    for j in i..k {
                        packed[base(k, i) + j] += z[i] * z[j];
                    }
                }
            }
            let (mut a1, mut a2) = (Vec::new(), Vec::new());
            let (mut e1, mut e2) = (Eigen::default(), Eigen::default());
            symmetric_eigen(k, &packed, &mut a1, &mut e1);
            symmetric_eigen_strided(k, &packed, &mut a2, &mut e2);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&e1.e), bits(&e2.e), "k {k} rank {rank}");
            assert_eq!(bits(&e1.v), bits(&e2.v), "k {k} rank {rank}");
        }
    }
}
