use super::*;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// A Poisson draw by inversion (Knuth), for the small means here.
fn poisson(s: &mut u64, mu: f64) -> f64 {
    let l = (-mu).exp();
    let (mut k, mut p) = (0.0, 1.0);
    loop {
        p *= lcg(s);
        if p <= l {
            return k;
        }
        k += 1.0;
    }
}

/// The study's design: an intercept and `k − 1` standard normal features,
/// `η` of spread about 0.5 around 0.5; Poisson counts, or Gamma amounts of
/// shape 2 (a sum of two exponentials).
fn stream(family: GlmFamily, k: usize, n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 500;
    let beta: Vec<f64> = (0..k - 1)
        .map(|_| normal(&mut s) * 0.5 / ((k - 1) as f64).sqrt())
        .collect();
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..k - 1).map(|_| normal(&mut s)).collect();
            let mu = (0.5 + x.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>()).exp();
            let y = match family {
                GlmFamily::Poisson => poisson(&mut s, mu),
                GlmFamily::Gamma => -0.5 * mu * (lcg(&mut s).ln() + lcg(&mut s).ln()),
                _ => unreachable!(),
            };
            (x, y)
        })
        .collect()
}

fn cfg(family: GlmFamily, nf: usize, refit_rows: u32) -> GlmCfg {
    GlmCfg {
        n_features: nf,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        family,
        link: family.default_link(),
        var_power: 1.5,
        ridge: 1.0,
        min_weight: 0.0,
        refit_rows,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: false,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    }
}

/// [`cfg`] and [`stream`], for the clock refit's tests beside these.
pub(super) fn cfg_of(family: GlmFamily, nf: usize, refit_rows: u32) -> GlmCfg {
    cfg(family, nf, refit_rows)
}

pub(super) fn stream_of(family: GlmFamily, k: usize, n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    stream(family, k, n, seed)
}

fn run(m: &mut Glm, rows: &[(Vec<f64>, f64)], w: impl Fn(usize) -> f64) -> Vec<f64> {
    rows.iter()
        .enumerate()
        .map(|(i, (x, y))| m.step(x, &[Some(*y)], 1.0, w(i)).pred[0])
        .collect()
}

fn x_len(rows: &[(Vec<f64>, f64)]) -> usize {
    rows.first().map_or(0, |(x, _)| x.len())
}

/// The rows' decayed mean weight of rows of weights `w`, the last the
/// newest, under a decay `lam` a row: `m = Σ λ^age w / Σ λ^age` over the
/// rows of weight above 0, at which the ridge is `R m` (1 at weights of 0
/// and 1; PLAN 788).
pub(super) fn own_size(w: &[f64], lam: f64) -> f64 {
    let n = w.len();
    let (mut s, mut c) = (0.0, 0.0);
    for (i, wi) in w.iter().enumerate() {
        if *wi > 0.0 {
            let f = lam.powi((n - 1 - i) as i32);
            s += f * wi;
            c += f;
        }
    }
    if s > 0.0 && c > 0.0 { s / c } else { 1.0 }
}

/// The batch target, `argmin Σ v d(y, μ)/2 + Σ P_i b_i²/2` (the refit's
/// penalty, [`buffer_penalties`]), by Newton with step
/// halving on full square systems solved by the oracle's LU (no arithmetic
/// of the model's Cholesky), from 0, for 200 passes: a step under 1e-6
/// is taken whole, since the objective's rounding can hide what it changes
/// and step halving would then stop short of the fit.
fn batch(c: &GlmCfg, rows: &[(Vec<f64>, f64)], v: &[f64]) -> Vec<f64> {
    let fam = c.family();
    let k = c.k_total();
    // The refit's penalty: its rows' own spreads at their weights.
    let mut buf = Vec::new();
    for ((x, y), vi) in rows.iter().zip(v) {
        buf.extend_from_slice(x);
        buf.push(*y);
        buf.push(*vi);
    }
    let pen = buffer_penalties(c, &buf, x_len(rows));
    let obj = |b: &[f64]| -> f64 {
        let mut f = 0.5 * pen.iter().zip(b).map(|(p, t)| p * t * t).sum::<f64>();
        for ((x, y), vi) in rows.iter().zip(v) {
            let (_, mu) = fam.mean(dot_aug(b, x, true)).unwrap();
            f += 0.5 * vi * fam.unit_deviance(*y, mu);
        }
        f
    };
    let mut b = vec![0.0; k];
    for _ in 0..200 {
        let mut hess = vec![0.0; k * k];
        let mut g: Vec<f64> = b.iter().zip(&pen).map(|(t, p)| -p * t).collect();
        for i in 0..k {
            hess[i * k + i] = pen[i];
        }
        for ((x, y), vi) in rows.iter().zip(v) {
            let xt: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
            let wk = fam.working(dot_aug(&b, x, true), *y).unwrap();
            for i in 0..k {
                g[i] += vi * wk.score * xt[i];
                for m in 0..k {
                    hess[i * k + m] += vi * wk.w * xt[i] * xt[m];
                }
            }
        }
        let d = oracle::solve(&hess, &g);
        let mut t = 1.0;
        let mut nb: Vec<f64> = b.iter().zip(&d).map(|(a, e)| a + e).collect();
        if d.iter().any(|e| e.abs() > 1e-6) {
            let f0 = obj(&b);
            while obj(&nb) > f0 && t > 1e-14 {
                t *= 0.5;
                nb = b.iter().zip(&d).map(|(a, e)| a + t * e).collect();
            }
        }
        b = nb;
    }
    b
}

fn max_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Without decay the increment form is the sums form `β_t = (G_t + P_t)⁻¹
/// h_t`, `h_t = h_{t−1} + H (β_{t−1} − β') + w W z x̃`, at the penalty
/// `P_t` of the row's own features (the module docs): the row scored at
/// `β'`, `(G_{t−1} + P_t + H) β' = (G_{t−1} + P_{t−1} + H) β_{t−1}`, the fit
/// before it re-solved at that penalty, `H` the intercept held by `R²/(R +
/// G₀₀)`. Checked row by
/// row against that sums form written longhand with the oracle's LU, `P_t`
/// 0 on the intercept and `R` times each feature's running mean square on
/// its slope, replayed from the rows, a capped row resetting `h` to `(G +
/// P) β`: the two share no solve, and agree to rounding (the bound is 1e-10
/// of the fit's size). Before review 584 the penalty's moves were a pull
/// to the fit before, `h_t = h_{t−1} + (P_t − P_{t−1}) β_{t−1} + w W z x̃`,
/// so a slope fitted while its feature had shown only small values kept
/// the size that small penalty allowed.
/// This is the Fisher recursion's algebra, so the target guard is off
/// here: a row it scales is scaled as a capped row is (`guard_tests.rs`
/// holds it); and so is the Poisson's second-order term
/// (`second_order_tests.rs`).
#[test]
fn the_increment_form_is_the_sums_form() {
    for family in [GlmFamily::Poisson, GlmFamily::Gamma] {
        let rows = stream(family, 4, 300, 3);
        let c = GlmCfg {
            max_step: 1.0,
            ..cfg(family, 3, 0)
        };
        let mut m = Glm::new(c.clone()).unwrap().unlevelled();
        m.work.unguarded = true;
        m.work.first_order = true;
        // The sums form is the frozen curvature's (the module docs).
        m.work.frozen_curvature = true;
        let fam = c.family();
        let k = 4;
        let mut g = vec![0.0; k * k];
        let mut h = vec![0.0; k];
        let mut b = vec![0.0; k];
        let mut msq = [0.0; 3];
        let mut pen_before = vec![0.0; k];
        for (n, (x, y)) in rows.iter().enumerate() {
            let f = 1.0 / (n + 1) as f64;
            for i in 0..3 {
                msq[i] += f * (x[i] * x[i] - msq[i]);
            }
            let mut pen = vec![0.0; k];
            for i in 0..3 {
                pen[i + 1] = c.ridge * msq[i];
            }
            if (0..k).any(|i| (pen[i] - pen_before[i]) * b[i] != 0.0) {
                // `(G + P' + H) β' = (G + P + H) β = h + H β`, `H` the
                // intercept held by `R²/(R + G₀₀)`; then `h = (G + P') β'`.
                let hold = c.ridge * c.ridge / (c.ridge + g[0]);
                let mut a = g.clone();
                for i in 0..k {
                    a[i * k + i] += pen[i];
                }
                a[0] += hold;
                let mut rhs = h.clone();
                rhs[0] += hold * b[0];
                let nb = oracle::solve(&a, &rhs);
                h[0] += hold * (b[0] - nb[0]);
                b = nb;
            }
            let xt: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
            let wk = fam.working(dot_aug(&b, x, true), *y).unwrap();
            for i in 0..k {
                for j in 0..k {
                    g[i * k + j] += wk.w * xt[i] * xt[j];
                }
                h[i] += wk.w * wk.z * xt[i];
            }
            let mut a = g.clone();
            for i in 0..k {
                a[i * k + i] += pen[i];
            }
            let mut nb = oracle::solve(&a, &h);
            let moved: f64 = xt
                .iter()
                .zip(nb.iter().zip(&b))
                .map(|(t, (n, o))| t * (n - o))
                .sum();
            if moved.abs() > 1.0 {
                for i in 0..k {
                    nb[i] = b[i] + (nb[i] - b[i]) / moved.abs();
                }
                h = (0..k)
                    .map(|i| (0..k).map(|j| a[i * k + j] * nb[j]).sum())
                    .collect();
            }
            b = nb;
            pen_before = pen;
            m.step(x, &[Some(*y)], 1.0, 1.0);
            let got = &m.coefficients()[0];
            let size = b.iter().fold(1.0_f64, |a, v| a.max(v.abs()));
            assert!(
                max_gap(got, &b) <= 1e-10 * size,
                "{family:?}: {got:?} vs {b:?}"
            );
        }
    }
}

/// With the buffer as long as the stream, the refit's answer is the batch
/// target itself: Newton by the oracle's LU from 0 agrees to 1e-13 (measured
/// 1.2e-15 for the Gamma and 1.1e-16 for the Poisson on macOS arm64, with
/// the platform's `exp` and `ln` and with the `libm` crate's in their
/// place). Both run to their rounding; while the refit stopped at a step of
/// 1e-11 that its last bits decided, the gap was 1.02e-9 on x86-64.
#[test]
fn the_refit_is_the_batch_fit_of_its_rows() {
    for family in [GlmFamily::Poisson, GlmFamily::Gamma] {
        let rows = stream(family, 4, 400, 7);
        let c = cfg(family, 3, 400);
        let mut m = Glm::new(c.clone()).unwrap();
        run(&mut m, &rows, |_| 1.0);
        let st = m.refit_status()[0];
        assert!(
            st.done && !st.failed && st.passes > 1 && st.passes < 30,
            "{st:?}"
        );
        let want = batch(&c, &rows, &vec![1.0; rows.len()]);
        let got = &m.coefficients()[0];
        assert!(
            max_gap(got, &want) < 1e-13,
            "{family:?}: {got:?} vs {want:?}"
        );
        assert_eq!(m.solve_failures(), 0);
    }
}

/// Under decay the refit weights each buffered row by the decays since it
/// and a row of weight 0 only ages the buffer: the batch target at those
/// weights, to 1e-13 (measured 1.1e-16).
#[test]
fn the_refit_reads_the_decayed_weights() {
    let rows = stream(GlmFamily::Poisson, 3, 300, 11);
    let lam: f64 = 0.99;
    let c = GlmCfg {
        decay: Decay::Lam(lam),
        ..cfg(GlmFamily::Poisson, 2, 250)
    };
    let w = |i: usize| match i % 7 {
        3 => 0.0,
        5 => 2.0,
        _ => 1.0,
    };
    let mut m = Glm::new(c.clone()).unwrap();
    // The 250th row of positive weight fills the buffer.
    let mut learned = 0;
    let n = rows
        .iter()
        .enumerate()
        .position(|(i, _)| {
            learned += usize::from(w(i) > 0.0);
            learned == 250
        })
        .unwrap()
        + 1;
    run(&mut m, &rows[..n], w);
    assert!(m.refit_status()[0].done);
    let v: Vec<f64> = (0..n)
        .map(|i| w(i) * lam.powi((n - 1 - i) as i32))
        .collect();
    // The ridge is `R` pseudo-rows of the rows' mean weight, `m = Σ λ^age
    // w / Σ λ^age` over the rows of weight above 0.
    let u = own_size(&(0..n).map(w).collect::<Vec<_>>(), lam);
    let at_u = GlmCfg {
        ridge: c.ridge * u,
        ..c.clone()
    };
    let want = batch(&at_u, &rows[..n], &v);
    assert!(max_gap(&m.coefficients()[0], &want) < 1e-13);
}

/// The online fit after the refit tracks the batch fit of every row: at
/// 3,000 rows and 4 coefficients within 0.02 of it (the study's gap at 10k
/// rows and 5 coefficients was 1e-3 in the worst of 50 seeds; at 3,000
/// rows a seed here is about 5e-3).
#[test]
fn the_online_fit_tracks_the_batch_fit() {
    for family in [GlmFamily::Poisson, GlmFamily::Gamma] {
        let rows = stream(family, 4, 3000, 5);
        let c = cfg(family, 3, default_glm_refit_rows(3, 1));
        let mut m = Glm::new(c.clone()).unwrap();
        run(&mut m, &rows, |_| 1.0);
        let want = batch(&c, &rows, &vec![1.0; rows.len()]);
        let gap = max_gap(&m.coefficients()[0], &want);
        assert!(gap < 0.02, "{family:?}: {gap}");
    }
}

/// Without decay a row of weight 0 changes nothing: the stream with those
/// rows, the first among them, is the stream without them to the bit, with
/// the refit and without it.
#[test]
fn a_zero_weight_row_is_no_row_without_decay() {
    let rows = stream(GlmFamily::Gamma, 3, 600, 2);
    for refit in [0, 200] {
        let c = GlmCfg {
            max_step: default_glm_max_step(refit),
            ..cfg(GlmFamily::Gamma, 2, refit)
        };
        let w = |i: usize| if i.is_multiple_of(5) { 0.0 } else { 1.0 };
        let mut with = Glm::new(c.clone()).unwrap();
        run(&mut with, &rows, w);
        let kept: Vec<_> = rows
            .iter()
            .enumerate()
            .filter(|(i, _)| w(*i) > 0.0)
            .map(|(_, r)| r.clone())
            .collect();
        let mut without = Glm::new(c).unwrap();
        run(&mut without, &kept, |_| 1.0);
        assert_eq!(with.gram, without.gram);
        assert_eq!(with.beta, without.beta);
        assert_eq!(with.refit, without.refit);
    }
}

/// Under decay a zero-weight row moves no coefficient and divides nothing,
/// the first row included.
#[test]
fn a_zero_weight_first_row_under_decay_is_finite() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(10.0),
        ..cfg(GlmFamily::Poisson, 2, 50)
    })
    .unwrap();
    let s = m.step(&[0.5, -1.0], &[Some(3.0)], 1.0, 0.0);
    assert_eq!(s.n_eff, 0.0);
    assert!(m.beta[0].iter().chain(&m.gram[0]).all(|v| *v == 0.0));
    m.step(&[0.5, -1.0], &[Some(3.0)], 1.0, 1.0);
    // The first row moves the unpenalized intercept alone: it fits the row
    // with no slope, the penalty's least.
    assert!(m.beta[0].iter().all(|v| v.is_finite()) && m.beta[0][0] != 0.0);
    let b = m.beta.clone();
    m.step(&[0.5, -1.0], &[Some(3.0)], 7.0, 0.0);
    assert_eq!(m.beta, b);
}

fn assert_steps_eq_bits(a: &Step, b: &Step) {
    assert_eq!(a.withheld, b.withheld);
    assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits());
    assert_eq!(a.pred.len(), b.pred.len());
    for (pa, pb) in a.pred.iter().zip(&b.pred) {
        assert_eq!(pa.to_bits(), pb.to_bits(), "{a:?} != {b:?}");
    }
    assert_eq!(a.target_n_eff.len(), b.target_n_eff.len());
    for (ta, tb) in a.target_n_eff.iter().zip(&b.target_n_eff) {
        assert_eq!(ta.to_bits(), tb.to_bits(), "{a:?} != {b:?}");
    }
    assert_eq!(a.extra, b.extra);
}

/// A target outside the family's support teaches nothing and counts
/// nothing toward its weight, as an absent one.
#[test]
fn a_target_outside_the_support_is_absent() {
    let rows = stream(GlmFamily::Gamma, 3, 50, 4);
    let c = cfg(GlmFamily::Gamma, 2, 20);
    let mut bad = Glm::new(c.clone()).unwrap();
    let mut none = Glm::new(c).unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        let (b, n) = if i % 3 == 1 {
            (Some(0.0), None)
        } else {
            (Some(*y), Some(*y))
        };
        assert_steps_eq_bits(&bad.step(x, &[b], 1.0, 1.0), &none.step(x, &[n], 1.0, 1.0));
    }
    assert_eq!(bad, none);
}

/// A capped row moves its own `η` by exactly the cap.
#[test]
fn the_cap_holds_a_rows_own_step() {
    let c = GlmCfg {
        max_step: 0.25,
        ..cfg(GlmFamily::Gamma, 2, 0)
    };
    let mut m = Glm::new(c).unwrap().unlevelled();
    let x = [1.5, -0.5];
    let before = dot_aug(&m.beta[0], &x, true);
    m.step(&x, &[Some(40.0)], 1.0, 1.0);
    let after = dot_aug(&m.beta[0], &x, true);
    assert!(
        ((after - before) - 0.25).abs() < 1e-15,
        "{}",
        after - before
    );
}

/// The start-up failure the refit and the cap exist for: Gamma with 20
/// coefficients from zero runs away on the plain recursion on this seed
/// (an `η` at the clip; the Fisher step alone, the target guard off), and
/// with either remedy stays near the truth.
#[test]
fn the_remedies_hold_the_start() {
    let rows = stream(GlmFamily::Gamma, 20, 2000, 0);
    let fit_of = |refit: u32, cap: f64, guarded: bool, level: bool| {
        let mut m = Glm::new(GlmCfg {
            max_step: cap,
            ..cfg(GlmFamily::Gamma, 19, refit)
        })
        .unwrap();
        if !level {
            m = m.unlevelled();
        }
        m.work.unguarded = !guarded;
        run(&mut m, &rows, |_| 1.0);
        (m.coefficients()[0][0] - 0.5).abs()
    };
    let fit = |refit: u32, cap: f64| fit_of(refit, cap, true, true);
    assert!(
        fit_of(0, f64::INFINITY, false, false) > 1.0,
        "the plain recursion held on this seed"
    );
    // The level's wait alone holds it: the rows enter `G` at the level
    // they identify, not at the falling fits of an unidentified start.
    assert!(fit_of(0, f64::INFINITY, false, true) < 0.1);
    assert!(fit(200, f64::INFINITY) < 0.1);
    assert!(fit(0, 1.0) < 0.1);
}

#[test]
fn predict_is_the_steps_prediction() {
    let rows = stream(GlmFamily::Poisson, 3, 400, 8);
    let mut m = Glm::new(GlmCfg {
        min_weight: 30.0,
        decay: Decay::Halflife(50.0),
        ..cfg(GlmFamily::Poisson, 2, 100)
    })
    .unwrap();
    for (x, y) in &rows {
        let p = m.predict(x, 1.0);
        let s = m.step(x, &[Some(*y)], 1.0, 1.0);
        assert_eq!(p.pred[0].to_bits(), s.pred[0].to_bits());
        assert_eq!(p.n_eff, s.n_eff);
    }
}

#[test]
fn the_canonical_links_fit_through_the_refit() {
    // Gamma's inverse link: the recursion's start has no mean, so nothing
    // is predicted before the refit, and after it the fit predicts.
    let rows = stream(GlmFamily::Gamma, 3, 400, 9);
    let mut m = Glm::new(GlmCfg {
        link: GlmLink::Inverse,
        ..cfg(GlmFamily::Gamma, 2, 100)
    })
    .unwrap();
    let preds = run(&mut m, &rows, |_| 1.0);
    assert!(preds[..100].iter().all(|p| p.is_nan()));
    assert!(preds[100..].iter().all(|p| p.is_finite() && *p > 0.0));
    let st = m.refit_status()[0];
    assert!(st.done && !st.failed, "{st:?}");
}

#[test]
fn cfg_validation_refuses_each_bad_field() {
    let base = cfg(GlmFamily::Poisson, 2, 10);
    let refused = |c: GlmCfg, what: &str| {
        let e = Glm::new(c).unwrap_err();
        assert!(e.contains(what), "{what}: {e}");
    };
    refused(
        GlmCfg {
            ridge: 0.0,
            ..base.clone()
        },
        "ridge must be above 0",
    );
    refused(
        GlmCfg {
            max_step: 0.0,
            ..base.clone()
        },
        "max_step must be above 0",
    );
    refused(
        GlmCfg {
            link: GlmLink::Logit,
            ..base.clone()
        },
        "takes the link log",
    );
    refused(
        GlmCfg {
            refit_rows: crate::MAX_REFIT_ROWS + 1,
            refit_clock: None,
            ..base.clone()
        },
        "past the cap of 262144 bytes",
    );
    refused(
        GlmCfg {
            family: GlmFamily::Gamma,
            link: GlmLink::Inverse,
            refit_rows: 0,
            refit_clock: None,
            ..base.clone()
        },
        "needs a refit of the first rows",
    );
    refused(
        GlmCfg {
            family: GlmFamily::Gamma,
            link: GlmLink::Inverse,
            fit_intercept: false,
            ..base.clone()
        },
        "fit_intercept is off",
    );
    refused(
        GlmCfg {
            family: GlmFamily::Tweedie,
            var_power: 2.0,
            ..base
        },
        "var_power must be above 1",
    );
}

#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let m = Glm::new(cfg(GlmFamily::Poisson, 2, 10)).unwrap();
    let mut s = m.state();
    if let ModelState::Glm(g) = &mut s.model {
        g.beta[0].pop();
    }
    let e = Glm::restore(&s).unwrap_err().to_string();
    assert!(e.contains("wrong shape"), "{e}");
    let mut s = m.state();
    if let ModelState::Glm(g) = &mut s.model {
        g.refit.clear();
    }
    assert!(Glm::restore(&s).is_err());
    let mut s = m.state();
    if let ModelState::Glm(g) = &mut s.model {
        g.refit[0].rows.push(1.0);
    }
    assert!(Glm::restore(&s).is_err());
}

/// A state saved mid-buffer and after the refit goes on as the model it
/// was saved from, to the bit.
#[test]
fn a_saved_state_goes_on_to_the_bit() {
    let rows = stream(GlmFamily::Poisson, 3, 300, 12);
    for cut in [0, 50, 150, 299] {
        let mut m = Glm::new(GlmCfg {
            decay: Decay::Halflife(80.0),
            ..cfg(GlmFamily::Poisson, 2, 100)
        })
        .unwrap();
        run(&mut m, &rows[..cut], |_| 1.0);
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let mut back = Glm::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        for (x, y) in &rows[cut..] {
            assert_steps_eq_bits(
                &back.step(x, &[Some(*y)], 1.0, 1.0),
                &m.step(x, &[Some(*y)], 1.0, 1.0),
            );
        }
        assert_eq!(back, m);
    }
}

#[test]
fn giving_the_refit_up_frees_its_rows() {
    let rows = stream(GlmFamily::Poisson, 3, 50, 1);
    let mut m = Glm::new(cfg(GlmFamily::Poisson, 2, 200)).unwrap();
    assert_eq!(m.refit_reservation(), 200 * 4 * 8);
    run(&mut m, &rows, |_| 1.0);
    m.refit_give_up();
    let st = m.refit_status()[0];
    assert!(st.done && st.over_budget && m.refit[0].rows.is_empty());
    run(&mut m, &rows, |_| 1.0);
    assert!(m.refit[0].rows.is_empty());
}

#[test]
fn the_default_refit_and_cap() {
    assert_eq!(default_glm_refit_rows(1, 1), 200);
    assert_eq!(default_glm_refit_rows(49, 1), 500);
    // No arbitrary `n_features > 100` cliff: held strictly to the group cap.
    // 100 features: 262,144 / (8 · 102) = 321 rows; 101 features: 262,144 / (8 · 103) = 318.
    // At 2 targets, 160 rows is under `2 k = 202`, so off.
    assert_eq!(default_glm_refit_rows(100, 1), 321);
    assert_eq!(default_glm_refit_rows(101, 1), 318);
    assert_eq!(default_glm_refit_rows(100, 2), 0);
    assert!(default_glm_adaptive_refit(
        101,
        1,
        true,
        GLM_GROUP_REFIT_CAP as u64
    ));
    assert!(!default_glm_adaptive_refit(
        100,
        2,
        true,
        GLM_GROUP_REFIT_CAP as u64
    ));
    for (nf, t) in [
        (1, 1),
        (20, 1),
        (20, 8),
        (50, 3),
        (100, 1),
        (101, 1),
        (100, 2),
    ] {
        let c = GlmCfg {
            n_targets: t,
            ..cfg(GlmFamily::Poisson, nf, default_glm_refit_rows(nf, t))
        };
        assert!(c.refit_bytes() <= GLM_GROUP_REFIT_CAP, "{nf} {t}");
        Glm::new(c).unwrap();
    }
    assert_eq!(default_glm_max_step(0), 1.0);
    assert!(default_glm_max_step(200).is_infinite());
}

/// The refit's buffers are the one part of the state whose size is not the
/// model's shape: a configuration past the group's cap is refused as it is
/// built, naming the bytes, and one at the cap holds no more than it says
/// however many rows run past the count.
#[test]
fn the_refit_buffer_is_held_to_the_groups_cap() {
    let at_cap = (GLM_GROUP_REFIT_CAP / (8 * 2 * 5)) as u32;
    let over = GlmCfg {
        n_targets: 2,
        ..cfg(GlmFamily::Poisson, 3, at_cap + 1)
    };
    let e = Glm::new(over).unwrap_err();
    assert!(
        e.contains("262160 bytes a group, past the cap of 262144") && e.contains("at most 3276,"),
        "{e}"
    );
    let c = GlmCfg {
        n_targets: 2,
        ..cfg(GlmFamily::Poisson, 3, at_cap)
    };
    assert_eq!(c.refit_bytes(), 262_080);
    let mut m = Glm::new(c.clone()).unwrap();
    let rows = stream(GlmFamily::Poisson, 4, 2 * at_cap as usize, 3);
    let mut most = 0;
    for (i, (x, y)) in rows.iter().enumerate() {
        m.step(x, &[Some(*y), Some(*y)], 1.0, 1.0);
        let held: usize = m.refit.iter().map(|r| 8 * r.rows.len()).sum();
        most = most.max(held);
        assert!(held <= c.refit_bytes(), "row {i}: {held}");
    }
    assert_eq!(
        most,
        8 * 2 * 5 * (at_cap as usize - 1),
        "the buffer filled to one row short"
    );
    assert!(m.refit.iter().all(|r| r.done && r.rows.is_empty()));
}

/// **The refit's answer does not hang on its inputs' last bits.** Another
/// platform's `exp`, `ln` and `powf` differ from this one's in the last
/// bit, which moves each row's working weight and response as a target one
/// ulp away does. Every target here is moved one ulp up, and the refit's
/// fit must move by rounding only, `1e-13 (1 + max|b|)`: measured at most
/// 2.2e-16 over these families, links and seeds. While the refit's last
/// passes were decided by comparing objectives below their rounding and it
/// stopped at a step of 1e-11, the same nudge moved the fit by up to
/// 5.5e-11 (Poisson), 2.0e-9 (Gamma, log), 3.6e-9 (Gamma, inverse), 7.7e-9
/// (Tweedie, log) and 1.3e-11 (Tweedie, power), and the committed state
/// fixture and golden pipeline failed on x86-64.
#[test]
fn the_refit_does_not_hang_on_the_last_bit() {
    let pairs = [
        (GlmFamily::Poisson, GlmLink::Log, GlmFamily::Poisson),
        (GlmFamily::Gamma, GlmLink::Log, GlmFamily::Gamma),
        (GlmFamily::Gamma, GlmLink::Inverse, GlmFamily::Gamma),
        (GlmFamily::Tweedie, GlmLink::Log, GlmFamily::Gamma),
        (GlmFamily::Tweedie, GlmLink::Power, GlmFamily::Gamma),
    ];
    for (family, link, draws) in pairs {
        for seed in 1..=8u64 {
            let (k, n) = (3 + (seed % 3) as usize, 20 + 15 * seed as usize);
            let c = GlmCfg {
                link,
                ..cfg(family, k - 1, n as u32)
            };
            let rows = stream(draws, k, n, seed);
            let buffer = |up: bool| -> Vec<f64> {
                let mut out = Vec::new();
                for (i, (x, y)) in rows.iter().enumerate() {
                    out.extend_from_slice(x);
                    // A target of 0 (a Poisson count) has no ulp to move
                    // by that a family's deviance reads the same way.
                    let y = if up && *y > 0.0 {
                        f64::from_bits(y.to_bits() + 1)
                    } else {
                        *y
                    };
                    out.push(y);
                    out.push(0.5 + 0.25 * (i % 4) as f64);
                }
                out
            };
            let (a, pa, ca) = refit_fit(&c, &buffer(false), k - 1).unwrap();
            let (b, _, cb) = refit_fit(&c, &buffer(true), k - 1).unwrap();
            assert!(
                ca && cb && pa < GLM_REFIT_PASSES,
                "{family:?} {link:?} {seed}"
            );
            let size = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let gap = max_gap(&a, &b);
            assert!(
                gap <= 1e-13 * (1.0 + size),
                "{family:?} {link:?} seed {seed}: one ulp in the targets moved the fit by \
                 {gap:e}: {a:?} vs {b:?}"
            );
        }
    }
}

/// A6: adaptive doubling refit commits once leverage (`h_max ≤ 1/16`) and Kish
/// count (`n_kish ≥ 16·edf`) settle, handles decay plateaus, isolated-outlier
/// plateaus, `max_state_bytes` cap commits without `state_over_cap`, high
/// feature counts (`n_features = 105`, no `k > 100` cliff), save/load mid
/// adaptive buffer, and zero-weight invariance.
#[test]
fn adaptive_refit_doubles_plateaus_caps_and_roundtrips() {
    // 1. Standard Poisson stream (k = 4): commits once h_max <= 1/16 and
    // n_kish >= 16*edf, and matches batch IRLS on those rows.
    let rows = stream(GlmFamily::Poisson, 4, 600, 91);
    let c = GlmCfg {
        adaptive_refit: true,
        ..cfg(GlmFamily::Poisson, 3, 0)
    };
    let mut m = Glm::new(c.clone()).unwrap();
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let st = m.refit_status()[0];
    assert!(
        st.done && !st.failed && (16..=512).contains(&st.learned),
        "standard adaptive commit: {st:?}"
    );
    assert!(m.state_over_cap().is_none());

    // 2. Save/load mid-adaptive-buffer (after 20 rows, past first check at 16)
    // and zero-weight rows both agree to the bit.
    let mut a = Glm::new(c.clone()).unwrap();
    for (x, y) in &rows[..20] {
        a.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let saved = rmp_serde::to_vec_named(&a.state()).unwrap();
    let mut b = Glm::restore(&rmp_serde::from_slice(&saved).unwrap()).unwrap();
    for (x, y) in &rows[20..] {
        let pa = a.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        let pb = b.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        assert_eq!(pa.to_bits(), pb.to_bits());
    }
    let mut wz = Glm::new(c.clone()).unwrap();
    let mut plain = Glm::new(c).unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        if i % 5 == 0 {
            wz.step(x, &[Some(*y)], 1.0, 0.0);
        }
        let pw = wz.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        let pp = plain.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        assert_eq!(pw.to_bits(), pp.to_bits());
    }

    // 3. Decay plateau: short half-life caps n_kish so adaptive refit commits
    // cleanly rather than buffering to cap.
    let c_dec = GlmCfg {
        decay: Decay::Halflife(5.0),
        adaptive_refit: true,
        ..cfg(GlmFamily::Poisson, 3, 0)
    };
    let mut m_dec = Glm::new(c_dec).unwrap();
    for (x, y) in &rows {
        m_dec.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m_dec.refit_status()[0].done && m_dec.refit_status()[0].learned <= 128);

    // 4. Isolated outlier plateau: one extreme high-leverage row pins h_max
    // near 1 while 95%+ of rows are well-behaved; adaptive refit commits cleanly.
    let mut out_rows = stream(GlmFamily::Poisson, 3, 600, 92);
    out_rows[0] = (vec![5.0, -5.0], 5000.0);
    let c_out = GlmCfg {
        adaptive_refit: true,
        ..cfg(GlmFamily::Poisson, 2, 0)
    };
    let mut m_out = Glm::new(c_out).unwrap();
    for (x, y) in &out_rows {
        m_out.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let st_out = m_out.refit_status()[0];
    assert!(st_out.done && st_out.learned <= 512, "{st_out:?}");

    // 5. Tight max_state_bytes: at the room (12 rows, below the first
    // check's 16) the buffer slides, never past the room and without
    // setting state_over_cap, and a later doubling's replay commits.
    let cap_bytes = 8 * (3 + 2) * 12; // room for 12 rows (below initial 16)
    let c_cap = GlmCfg {
        max_state_bytes: Some(cap_bytes),
        adaptive_refit: true,
        ..cfg(GlmFamily::Poisson, 3, 0)
    };
    let mut m_cap = Glm::new(c_cap).unwrap();
    for (x, y) in &rows[..30] {
        m_cap.step(x, &[Some(*y)], 1.0, 1.0);
        let r = &m_cap.refit[0];
        assert!(
            r.held() < 12 && r.rows.len() == r.held() as usize * 5,
            "{r:?}"
        );
    }
    let st = m_cap.refit_status()[0];
    assert!(!st.done && st.at_room && st.learned == 30, "{st:?}");
    assert!(m_cap.refit[0].frozen > 0 && m_cap.take_room_notice() == Some(0));
    assert!(m_cap.take_room_notice().is_none());
    for (x, y) in &rows[30..] {
        m_cap.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let st = m_cap.refit_status()[0];
    assert!(st.done && st.at_room, "{st:?}");
    assert!(m_cap.refit[0].frozen == 0 && m_cap.refit[0].frozen_gram.is_empty());
    assert!(m_cap.state_over_cap().is_none());

    // 6. No k > 100 cliff: n_features = 105 fits inside default 256 KiB cap
    // (306 rows >= 2 * 106 = 212) and refits cleanly: its first check at 212
    // rows does not commit, and the room's 306 slide it, never past the
    // room: at about two rows a coefficient the recursion from the fit of
    // 212 rows lags the fit of 424 by 13 standard errors in its worst
    // direction, from 424 to 848 by 0.72, and to 6,784 by 0.32.
    assert!(default_glm_adaptive_refit(
        105,
        1,
        true,
        GLM_GROUP_REFIT_CAP as u64
    ));
    let wide = stream(GlmFamily::Poisson, 106, 1000, 93);
    let c_wide = GlmCfg {
        adaptive_refit: true,
        ..cfg(GlmFamily::Poisson, 105, 0)
    };
    let mut m_wide = Glm::new(c_wide).unwrap();
    for (x, y) in &wide {
        m_wide.step(x, &[Some(*y)], 1.0, 1.0);
        assert!(m_wide.refit[0].held() < 306);
    }
    let st_w = m_wide.refit_status()[0];
    assert!(!st_w.done && !st_w.failed && st_w.at_room, "{st_w:?}");
    let replays: Vec<f64> = m_wide.work.checks.iter().map(|c| c.replay).collect();
    assert!(replays[1] > 10.0 && replays[2] < 1.0, "{replays:?}");
    assert!(m_wide.state_over_cap().is_none());
}

/// The replay under a decay (`expectile-cost-815`, beside PLAN 815): once
/// the rows held at the last try have faded to the plateau, the recursion
/// run since that try has all but forgotten the fit it started from, so its
/// replay reads the recursion's own lag behind the decayed batch fit, which
/// a later commit does not change. With the replay held refusing, the first
/// try at the plateau commits, before the room and while the buffer slides;
/// before, such a buffer slid for the stream's life.
#[test]
fn a_try_at_the_decay_plateau_commits_with_the_replay_refusing() {
    for (cap, seed) in [(None, 1), (Some(2_000u64), 2)] {
        let mut c = cfg(GlmFamily::Poisson, 2, 0);
        c.adaptive_refit = true;
        c.decay = Decay::Halflife(8.0);
        c.max_state_bytes = cap;
        let room = c.adaptive_cap_rows();
        let mut m = Glm::new(c).unwrap();
        m.work.replay_refused = true;
        for (x, y) in stream(GlmFamily::Poisson, 3, 4_000, seed) {
            m.step(&x, &[Some(y)], 1.0, 1.0);
            if m.refit[0].done {
                break;
            }
        }
        let r = &m.refit[0];
        assert!(r.done, "cap {cap:?}: {:?}", m.work.checks.len());
        let last = m.work.checks.last().expect("a try");
        assert!(last.commit && last.plateau && last.replay.is_infinite());
        // Every earlier try is off the plateau: the commit is the first on it.
        let n = m.work.checks.len();
        assert!(m.work.checks[..n - 1].iter().all(|c| !c.plateau));
        assert_eq!(
            r.at_room,
            cap.is_some(),
            "room {room}, learned {}",
            r.learned
        );
    }
}

/// PLAN 828: O(1) running decay factor on `glm`'s refit buffer renormalizes
/// cleanly across 650+ half-lives, handles `lam == 0` giant gaps and extreme
/// weights (`w / decay > 1e300`), round-trips bit-identically mid-decay, and
/// refuses corrupted `decay` values on restore.
#[test]
fn buffer_decay_factor_renormalizes_guards_bounds_and_round_trips() {
    let rows = stream(GlmFamily::Poisson, 3, 700, 19);
    let mut c = cfg(GlmFamily::Poisson, 2, 700);
    c.decay = Decay::Halflife(1.0);
    let mut m = Glm::new(c).unwrap();
    let mut renorm_seen = false;
    let mut prev_decay = 1.0_f64;
    for (i, (x, y)) in rows[..650].iter().enumerate() {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        let d = m.refit[0].decay;
        assert!((1e-150..=1.0).contains(&d), "row {i}: decay={d}");
        if d > prev_decay {
            renorm_seen = true;
        }
        prev_decay = d;
    }
    assert!(
        renorm_seen,
        "650 half-lives must cross the 1e-150 renorm threshold"
    );

    // Bit-identical mid-decay save/restore continuation through commit.
    let saved = m.state();
    let mut restored = Glm::restore(&saved).unwrap();
    assert_eq!(restored, m);
    for (x, y) in &rows[650..700] {
        let a = m.step(x, &[Some(*y)], 1.0, 1.0);
        let b = restored.step(x, &[Some(*y)], 1.0, 1.0);
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits());
        assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits());
    }
    assert!(m.refit[0].done && m.refit[0].decay == 1.0);

    // `lam == 0` giant gap + extreme arrival weight (`w / decay > 1e300`).
    let mut c2 = cfg(GlmFamily::Poisson, 2, 600);
    c2.decay = Decay::Halflife(1.0);
    let mut m2 = Glm::new(c2).unwrap();
    for (x, y) in &rows[..10] {
        m2.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m2.refit[0].decay < 1.0);
    m2.step(&rows[10].0, &[Some(rows[10].1)], 1e6, 1.0);
    assert_eq!(m2.refit[0].decay, 1.0);
    assert!(m2.refit[0].rows.iter().all(|v| v.is_finite()));
    let width = m2.cfg.buffer_width();
    for row in m2.refit[0].rows[..10 * width].chunks_exact(width) {
        assert_eq!(row[3], 0.0, "aged rows before giant gap zeroed");
    }
    assert_eq!(m2.refit[0].rows[10 * width + 3], 1.0);

    // Extreme `w / decay > 1e300` guard (e.g. restored state with tiny `decay`
    // receiving a large valid weight `w <= INPUT_BOUND = 1e100`).
    let mut m3 = Glm::new(GlmCfg {
        decay: Decay::Halflife(10.0),
        ..cfg(GlmFamily::Poisson, 2, 50)
    })
    .unwrap();
    for (x, y) in &rows[..5] {
        m3.step(x, &[Some(*y)], 1.0, 1.0);
    }
    m3.refit[0].decay = 1e-220;
    let mut m3 = Glm::restore(&m3.state()).unwrap();
    m3.step(&rows[5].0, &[Some(rows[5].1)], 0.0, 1e90);
    assert_eq!(m3.refit[0].decay, 1.0);
    assert!(m3.refit[0].rows.iter().all(|v| v.is_finite()));
    assert_eq!(m3.refit[0].rows[5 * width + 3], 1e90);

    // Corrupted `decay` values are refused on restore.
    let mut c3 = cfg(GlmFamily::Poisson, 2, 50);
    c3.decay = Decay::Halflife(10.0);
    let mut base = Glm::new(c3).unwrap();
    base.step(&rows[0].0, &[Some(rows[0].1)], 1.0, 1.0);
    for bad_d in [0.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        let mut bad = base.clone();
        bad.refit[0].decay = bad_d;
        assert!(
            Glm::restore(&bad.state()).is_err(),
            "decay {bad_d} must be rejected"
        );
    }
    let mut empty_bad = base.clone();
    empty_bad.refit[0].free();
    empty_bad.refit[0].done = true;
    empty_bad.refit[0].decay = 0.5;
    assert!(Glm::restore(&empty_bad.state()).is_err());
}
