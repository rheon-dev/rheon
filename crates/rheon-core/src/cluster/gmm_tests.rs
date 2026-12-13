//! The mixture's recursion and its gated start: the read against the
//! mixture density written out, the online step against batch EM on the
//! same rows, the start's three conditions and its fixed order, the
//! buffer's bound, zero-weight rows, and a mid-stream save and load
//! continuing to the bit.

use super::*;

/// A seeded stream from `K` separated Gaussian components in two
/// dimensions, means `(4 j, 3 j)`, the covariances of the study's pair.
fn stream(n: usize, kk: usize, seed: u64) -> Vec<[f64; 2]> {
    let mut rng = SplitMix64::new(seed);
    let mut normal = || {
        let (u, v) = (rng.uniform().max(1e-300), rng.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    let covs: [[f64; 3]; 3] = [[1.0, 0.5, 1.0], [1.5, -0.4, 0.8], [0.7, 0.1, 0.6]];
    (0..n)
        .map(|t| {
            // Component weights 0.35 / 0.65 (two), or by the row's index.
            let j = if kk == 1 {
                0
            } else if kk == 2 {
                usize::from((t * 7919 % 100) >= 35)
            } else {
                t * 7919 % kk
            };
            let [a, b, c] = covs[j % 3];
            let (l11, l21) = (a.sqrt(), b / a.sqrt());
            let l22 = (c - l21 * l21).sqrt();
            let (z1, z2) = (normal(), normal());
            [
                4.0 * j as f64 + l11 * z1,
                3.0 * j as f64 + l21 * z1 + l22 * z2,
            ]
        })
        .collect()
}

const ALL: [GmmCovariance; 4] = [
    GmmCovariance::Full,
    GmmCovariance::Diag,
    GmmCovariance::Spherical,
    GmmCovariance::Tied,
];

fn feed(g: &mut Gmm, rows: &[[f64; 2]], lam: f64) {
    for x in rows {
        g.learn(x, 1.0, lam);
    }
}

#[test]
fn a_separated_stream_starts_and_orders_its_components_by_weight() {
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Full)).unwrap();
    assert_eq!(g.wait(), Some(GmmWait::WarmUp));
    let rows = stream(4000, 2, 1);
    let mut started_at = None;
    for (t, x) in rows.iter().enumerate() {
        g.learn(x, 1.0, 1.0);
        if started_at.is_none() && g.started() {
            started_at = Some(t + 1);
        }
    }
    let at = started_at.expect("a separated pair starts");
    // The start is tried at doublings of the buffer, so it fires at one.
    assert!(at.is_power_of_two(), "started at {at}");
    let p = g.parameters().unwrap();
    // Largest first: 0.65 at (4, 3), then 0.35 at the origin.
    assert!(p.weights[0] > p.weights[1]);
    assert!(
        (p.means[0] - 4.0).abs() < 0.2 && (p.means[1] - 3.0).abs() < 0.2,
        "{p:?}"
    );
    assert!(p.means[2].abs() < 0.2 && p.means[3].abs() < 0.2, "{p:?}");
    assert!((p.weights[0] - 0.65).abs() < 0.03, "{p:?}");
}

#[test]
fn the_coefficients_are_each_components_weight_mean_and_packed_covariance() {
    for cov in ALL {
        let mut g = Gmm::new(GmmCfg::new(2, 2, cov)).unwrap();
        assert_eq!(g.coefficients(), None);
        feed(&mut g, &stream(2000, 2, 1), 1.0);
        let (p, c) = (g.parameters().unwrap(), g.coefficients().unwrap());
        assert_eq!(c.len(), 2);
        for (j, row) in c.iter().enumerate() {
            let want: Vec<f64> = match cov {
                GmmCovariance::Full => {
                    let s = &p.covs[4 * j..4 * j + 4];
                    vec![
                        p.weights[j],
                        p.means[2 * j],
                        p.means[2 * j + 1],
                        s[0],
                        s[1],
                        s[3],
                    ]
                }
                GmmCovariance::Diag => {
                    let s = &p.covs[2 * j..2 * j + 2];
                    vec![p.weights[j], p.means[2 * j], p.means[2 * j + 1], s[0], s[1]]
                }
                GmmCovariance::Spherical => {
                    vec![p.weights[j], p.means[2 * j], p.means[2 * j + 1], p.covs[j]]
                }
                GmmCovariance::Tied => {
                    let s = &p.covs[..4];
                    vec![
                        p.weights[j],
                        p.means[2 * j],
                        p.means[2 * j + 1],
                        s[0],
                        s[1],
                        s[3],
                    ]
                }
            };
            assert_eq!(row, &want, "{cov:?} component {j}");
        }
    }
}

#[test]
fn one_cluster_asked_for_two_never_starts() {
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Full)).unwrap();
    feed(&mut g, &stream(3000, 1, 2), 1.0);
    assert!(!g.started());
    assert_eq!(g.wait(), Some(GmmWait::NotSeparated));
}

/// Condition 2 out of sample, on both sides of its bound: the try that
/// starts a separated pair, replayed with `delta_bic` just above and just
/// below twice the held-out margin of the last try's two fits on the rows
/// since. Above it the start is deferred as not separated, though the
/// in-sample BIC passes it by more; below it the start is taken. The cut
/// is `delta_bic` plus the try's share of the spent evidence.
#[test]
fn the_held_out_margin_defers_a_start_below_delta_bic_and_takes_one_above() {
    let rows = stream(4000, 2, 1);
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Full)).unwrap();
    let at = rows
        .iter()
        .position(|x| {
            g.learn(x, 1.0, 1.0);
            g.started()
        })
        .expect("a separated pair starts");
    // The state before the starting row: the last try's two fits, and the
    // buffer they are scored on with that row added.
    let mut before = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Full)).unwrap();
    feed(&mut before, &rows[..at], 1.0);
    let (prev, seen) = before.last_fit.clone().expect("a last try");
    let fewer = before
        .last_fewer
        .clone()
        .expect("a last fit of one component");
    let mut xs = before.buf_x.clone();
    xs.extend_from_slice(&rows[at]);
    let mut ws = before.buf_w.clone();
    ws.push(1.0);
    let cfg = before.cfg.clone();
    let (floor, sd) = buffer_floor_and_sd(&cfg, &xs, &ws).unwrap();
    let (new_x, new_w) = (&xs[seen * 2..], &ws[seen..]);
    let margin = kish(new_w)
        * (mean_loglik(&cfg, &floor, &prev, new_x, new_w)
            - mean_loglik(&cfg, &floor, &fewer, new_x, new_w));
    assert!(margin > 0.0 && margin.is_finite(), "{margin}");
    // The in-sample BIC's margin on the whole buffer passes either bound.
    let fit = best_fit(&cfg, &floor, sd.as_deref(), &xs, &ws, 2, Some(&prev))
        .unwrap()
        .0;
    let one = best_fit(&cfg, &floor, sd.as_deref(), &xs, &ws, 1, None)
        .unwrap()
        .0;
    let n = kish(&ws);
    let bic = |f: &Fit, c: usize| {
        let p = (c - 1) + c * 2 + cfg.covariance.params(2, c);
        -2.0 * n * mean_loglik(&cfg, &floor, f, &xs, &ws) + p as f64 * n.ln()
    };
    assert!(bic(&one, 1) - bic(&fit, 2) > 2.0 * margin * 1.01);
    // The test is the `held_out_tests + 1`-th: its cut is `delta_bic + 2 ln
    // (j (j + 1))`, the evidence spent over the tries (review X1-6).
    let j = before.held_out_tests + 1;
    let spent = held_out_cut(0.0, j);
    assert!(j == 1 || spent > 2.0 * 2f64.ln(), "{j} {spent}");
    for (scale, starts) in [(1.0 + 1e-9, false), (1.0 - 1e-9, true)] {
        let mut g = before.clone();
        g.cfg.delta_bic = (2.0 * margin - spent) * scale;
        g.learn(&rows[at], 1.0, 1.0);
        assert_eq!(g.started(), starts, "{scale}");
        if !starts {
            assert_eq!(g.wait(), Some(GmmWait::NotSeparated));
        }
    }
}

#[test]
fn one_component_starts_once_its_fit_stops_moving() {
    let mut g = Gmm::new(GmmCfg::new(2, 1, GmmCovariance::Diag)).unwrap();
    feed(&mut g, &stream(500, 1, 3), 1.0);
    assert!(g.started());
}

/// A buffer that cannot hold the rows condition 1 needs is refused at the
/// call, both sides of the bound (review 584 M19-3): two full components of
/// two features need six rows each, beside 384 bytes of parameters and
/// kept fits.
#[test]
fn a_buffer_that_could_never_start_is_refused_at_the_call() {
    let cfg = GmmCfg::new(2, 2, GmmCovariance::Full);
    assert_eq!(cfg.fixed_bytes(), 384);
    let at = |bytes: u64| {
        Gmm::new(GmmCfg {
            max_state_bytes: bytes,
            ..cfg.clone()
        })
    };
    assert!(at(384 + 12 * 24).is_ok());
    let e = at(384 + 12 * 24 - 1).unwrap_err();
    assert!(
        e.contains("could never start") && e.contains("at least 672"),
        "{e}"
    );
    // Past the 64 MiB a cap was once held to: the user's (PLAN 700).
    assert!(at((64 << 20) + 1).is_ok());
}

/// A buffer at its bound keeps its newest rows and goes on trying, so a
/// stream that becomes a mixture after its first rows still starts, and
/// the buffer stays within its cap (review 584 M19-3: the bound was final).
#[test]
fn a_full_buffer_keeps_its_newest_rows_and_goes_on_trying() {
    let mut cfg = GmmCfg::new(2, 2, GmmCovariance::Full);
    cfg.max_state_bytes = cfg.fixed_bytes() + 24 * 400;
    let mut g = Gmm::new(cfg).unwrap();
    // One blob first, a mixture from row 2,000.
    feed(&mut g, &stream(2000, 1, 4), 1.0);
    assert!(!g.started());
    assert!(g.buffer_bytes() <= 24 * 400);
    feed(&mut g, &stream(3000, 2, 5), 1.0);
    assert!(g.started(), "{:?}", g.wait());
}

/// The mixture density of a 2-d row, written out with the 2 × 2 inverse
/// and determinant.
fn density(p: &Fit, x: &[f64; 2]) -> (Vec<f64>, f64) {
    let kk = p.weights.len();
    let terms: Vec<f64> = (0..kk)
        .map(|j| {
            let c = &p.covs[j * 4..(j + 1) * 4];
            let det = c[0] * c[3] - c[1] * c[2];
            let (d0, d1) = (x[0] - p.means[j * 2], x[1] - p.means[j * 2 + 1]);
            let q = (c[3] * d0 * d0 - 2.0 * c[1] * d0 * d1 + c[0] * d1 * d1) / det;
            p.weights[j] * (-0.5 * q).exp() / (std::f64::consts::TAU * det.sqrt())
        })
        .collect();
    let f: f64 = terms.iter().sum();
    (terms.iter().map(|t| t / f).collect(), f.ln())
}

#[test]
fn the_read_is_the_mixture_density_and_its_responsibilities() {
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Full)).unwrap();
    feed(&mut g, &stream(3000, 2, 5), 1.0);
    let p = g.parameters().unwrap();
    for x in [[0.3, -0.2], [2.0, 1.5], [4.5, 2.0], [9.0, -7.0]] {
        let r = g.read(&x).unwrap();
        let (resp, logf) = density(&p, &x);
        assert!(
            (r.log_density - logf).abs() < 1e-12 * logf.abs().max(1.0),
            "{x:?}"
        );
        for (a, b) in r.resp.iter().zip(&resp) {
            assert!((a - b).abs() < 1e-12, "{x:?}");
        }
        assert!((r.resp.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert_eq!(r.cluster, usize::from(r.resp[1] > r.resp[0]));
    }
}

#[test]
fn the_online_fit_is_batch_em_on_the_same_rows_within_its_error() {
    for cov in ALL {
        let rows = stream(20000, 2, 6);
        let mut g = Gmm::new(GmmCfg::new(2, 2, cov)).unwrap();
        feed(&mut g, &rows, 1.0);
        let p = g.parameters().unwrap();
        let xs: Vec<f64> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        let ws = vec![1.0; rows.len()];
        let mut cfg = g.cfg().clone();
        cfg.tol = 1e-10;
        cfg.max_iter = 1000;
        let (floor, sd) = buffer_floor_and_sd(&cfg, &xs, &ws).unwrap();
        let b = best_fit(&cfg, &floor, sd.as_deref(), &xs, &ws, 2, None)
            .unwrap()
            .0;
        // Match by the first mean coordinate; the batch fit is not ordered.
        let order: Vec<usize> = if (b.means[0] - p.means[0]).abs() < 1.0 {
            vec![0, 1]
        } else {
            vec![1, 0]
        };
        for (j, &bj) in order.iter().enumerate() {
            // Within a tenth of a unit on means of unit-variance clusters
            // at 20,000 rows: a separated pair, where one pass of online EM
            // lands within one batch standard error of batch EM.
            for i in 0..2 {
                assert!(
                    (p.means[j * 2 + i] - b.means[bj * 2 + i]).abs() < 0.05,
                    "{cov:?} {p:?} {b:?}"
                );
            }
            assert!((p.weights[j] - b.weights[bj]).abs() < 0.01, "{cov:?}");
        }
        // The covariances too, each read as the type keeps it (`reg_covar`
        // is in the online read and not in the batch fit's moments).
        let per = cov.per(2);
        let (pc, bc) = (p.covs.len(), b.covs.len());
        assert_eq!(pc, bc, "{cov:?}");
        for (j, &bj) in order.iter().enumerate() {
            let at = |o: usize| if per == 0 { 0 } else { o * per };
            for i in 0..per.max(if per == 0 { 4 } else { 0 }) {
                let (a, c) = (p.covs[at(j) + i], b.covs[at(bj) + i]);
                assert!((a - c).abs() < 0.06, "{cov:?} {a} {c}");
            }
        }
    }
}

#[test]
fn a_zero_weight_row_decays_the_weights_and_moves_no_mean_or_covariance() {
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Full)).unwrap();
    feed(&mut g, &stream(3000, 2, 7), 0.999);
    let before = g.parameters().unwrap();
    let n = g.n_eff();
    g.learn(&[100.0, -50.0], 0.0, 0.999);
    let after = g.parameters().unwrap();
    assert_eq!(before.means, after.means);
    assert_eq!(before.covs, after.covs);
    assert!((g.n_eff() - 0.999 * n).abs() < 1e-9 * n);
    // A zero-weight first row of an empty model leaves nothing.
    let mut e = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Diag)).unwrap();
    e.learn(&[1.0, 2.0], 0.0, 0.9);
    assert_eq!(e.n_eff(), 0.0);
    assert_eq!(e.buffer_bytes(), 0);
}

#[test]
fn a_mid_stream_save_and_load_continues_to_the_bit() {
    for cov in ALL {
        let rows = stream(3000, 2, 8);
        for cut in [3, 600, 2000] {
            let mut a = Gmm::new(GmmCfg::new(2, 2, cov)).unwrap();
            feed(&mut a, &rows[..cut], 0.9995);
            let saved = rmp_serde::to_vec_named(&a).unwrap();
            let mut b: Gmm = rmp_serde::from_slice(&saved).unwrap();
            assert_eq!(rmp_serde::to_vec_named(&b).unwrap(), saved);
            for x in &rows[cut..] {
                let (ra, rb) = (a.read(x), b.read(x));
                assert_eq!(
                    ra.as_ref().map(|r| (r.log_density.to_bits(), r.cluster)),
                    rb.as_ref().map(|r| (r.log_density.to_bits(), r.cluster)),
                    "{cov:?} cut {cut}"
                );
                a.learn(x, 1.0, 0.9995);
                b.learn(x, 1.0, 0.9995);
            }
            assert_eq!(
                rmp_serde::to_vec_named(&a).unwrap(),
                rmp_serde::to_vec_named(&b).unwrap()
            );
        }
    }
}

#[test]
fn a_far_row_gets_a_finite_read() {
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Full)).unwrap();
    feed(&mut g, &stream(3000, 2, 9), 1.0);
    let r = g.read(&[1e6, -1e6]).unwrap();
    assert!(r.log_density.is_finite() && r.resp.iter().all(|v| v.is_finite()));
}

#[test]
fn refusals_name_the_setting() {
    let bad = |f: fn(&mut GmmCfg)| {
        let mut c = GmmCfg::new(2, 2, GmmCovariance::Full);
        f(&mut c);
        Gmm::new(c).unwrap_err()
    };
    assert!(bad(|c| c.n_components = 0).contains("n_components"));
    assert!(bad(|c| c.reg_covar = GmmRegCovar::Absolute(0.0)).contains("reg_covar"));
    assert!(bad(|c| c.delta_bic = -1.0).contains("delta_bic"));
    assert!(bad(|c| c.tol = f64::NAN).contains("tol"));
}

#[test]
fn spherical_reads_the_mean_variance_and_tied_one_shared_covariance() {
    let rows = stream(4000, 2, 11);
    let xs: Vec<f64> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    let ws = vec![1.0; rows.len()];
    // The M-steps, from fixed responsibilities, against their definitions:
    // spherical's variance is the mean of the diagonal's, and tied's
    // covariance is the components' scatter summed over the total mass.
    let resp: Vec<f64> = rows
        .iter()
        .flat_map(|r| if r[0] > 2.0 { [0.9, 0.1] } else { [0.2, 0.8] })
        .collect();
    let cfg = |c| GmmCfg::new(2, 2, c);
    let full = m_step(&cfg(GmmCovariance::Full), &xs, &ws, &resp, 2).unwrap();
    let diag = m_step(&cfg(GmmCovariance::Diag), &xs, &ws, &resp, 2).unwrap();
    let sph = m_step(&cfg(GmmCovariance::Spherical), &xs, &ws, &resp, 2).unwrap();
    let tied = m_step(&cfg(GmmCovariance::Tied), &xs, &ws, &resp, 2).unwrap();
    for j in 0..2 {
        let want = (diag.covs[2 * j] + diag.covs[2 * j + 1]) / 2.0;
        assert!((sph.covs[j] - want).abs() < 1e-12 * want, "{j}");
    }
    let total: f64 = full.mass.iter().sum();
    for i in 0..4 {
        let want = (full.mass[0] * full.covs[i] + full.mass[1] * full.covs[4 + i]) / total;
        assert!((tied.covs[i] - want).abs() < 1e-12, "{i}");
    }
    // Online, tied's total form is the same covariance as the components'
    // scatter: `C_total − Σ π_j (μ_j − m)(μ_j − m)ᵀ`, symmetric and definite.
    let mut g = Gmm::new(cfg(GmmCovariance::Tied)).unwrap();
    feed(&mut g, &rows, 0.999);
    let p = g.parameters().unwrap();
    assert_eq!(p.covs.len(), 4);
    assert_eq!(p.covs[1], p.covs[2]);
    assert!(strictly_pd(&p.covs, 2));
    let c = g.coefficients().unwrap();
    assert_eq!(
        c[0][3..],
        c[1][3..],
        "every row carries the shared covariance"
    );
}

#[test]
fn every_type_starts_on_a_separated_pair_and_never_on_one_cluster() {
    for cov in ALL {
        let mut g = Gmm::new(GmmCfg::new(2, 2, cov)).unwrap();
        feed(&mut g, &stream(4000, 2, 12), 1.0);
        assert!(g.started(), "{cov:?}");
        // The one cluster is correlated, which a diagonal or spherical
        // mixture fits better with two components: those two may start.
        if matches!(cov, GmmCovariance::Full | GmmCovariance::Tied) {
            let mut one = Gmm::new(GmmCfg::new(2, 2, cov)).unwrap();
            feed(&mut one, &stream(3000, 1, 13), 1.0);
            assert!(!one.started(), "{cov:?}");
        }
    }
}

/// A count of components is a field of the output each, so one past the
/// ceiling is refused by name before anything is sized to it.
#[test]
fn a_count_of_components_past_the_ceiling_is_refused() {
    let cfg = GmmCfg {
        max_state_bytes: 64 << 20,
        ..GmmCfg::new(2, GmmCfg::MAX_COMPONENTS, GmmCovariance::Full)
    };
    assert!(Gmm::new(cfg.clone()).is_ok());
    let past = GmmCfg {
        n_components: GmmCfg::MAX_COMPONENTS + 1,
        ..cfg
    };
    let e = Gmm::new(past).unwrap_err();
    assert!(
        e.starts_with("gmm: n_components must be at most 65536, but it is 65537."),
        "{e}"
    );
}

/// Rows of `k` features from `kk` unit-spread components whose means are
/// `spread · j` on the first coordinate, 0 elsewhere.
fn wide(n: usize, k: usize, kk: usize, spread: f64, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = SplitMix64::new(seed);
    let mut normal = || {
        let (u, v) = (rng.uniform().max(1e-300), rng.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    (0..n)
        .map(|t| {
            let j = t * 7919 % kk;
            (0..k)
                .map(|i| normal() + if i == 0 { spread * j as f64 } else { 0.0 })
                .collect()
        })
        .collect()
}

/// Ten features, three components four spreads apart, the default cap
/// (review 584 M19-1): ranked by likelihood alone, a fit with a component
/// of fewer rows than dimensions won every try and was carried to the next
/// as its warm start, and the replay never started. Ranked by identified
/// first, it starts; and a fit its rows do not identify is never kept for
/// the next try.
#[test]
#[ignore = "extended: a statistical test, 4 seeds of 30,000 rows"]
fn ten_features_and_three_components_start_under_the_default_cap() {
    let mut started = 0;
    for seed in 1..=4u64 {
        let mut g = Gmm::new(GmmCfg::new(10, 3, GmmCovariance::Full)).unwrap();
        for x in wide(30_000, 10, 3, 4.0, seed) {
            g.learn(&x, 1.0, 1.0);
            if let Some((f, _)) = g.last_fit.as_ref() {
                let (floor, _) = buffer_floor_and_sd(&g.cfg, &g.buf_x, &g.buf_w).unwrap();
                assert!(
                    identified(&g.cfg, &floor, f),
                    "seed {seed}: a pinned fit was kept"
                );
            }
            if g.started() {
                started += 1;
                break;
            }
        }
    }
    assert!(started >= 3, "{started} of 4 started");
}

/// Condition 2 without a `K − 1` fit, and a fit that ran to `max_iter`,
/// are no evidence (review 584 M19-10): with `max_iter = 1` no stream
/// starts, since no EM converges in one step.
#[test]
fn a_fit_that_ran_to_max_iter_does_not_start() {
    let mut cfg = GmmCfg::new(2, 2, GmmCovariance::Full);
    cfg.max_iter = 1;
    let mut g = Gmm::new(cfg).unwrap();
    feed(&mut g, &stream(4000, 2, 1), 1.0);
    assert!(!g.started());
    assert_eq!(g.wait(), Some(GmmWait::Moving));
}

/// A component weight or a buffered weight no stream writes is refused on
/// load, as `krls` refuses its own (review 584 M19-9).
#[test]
fn a_damaged_weight_is_refused_on_load() {
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Diag)).unwrap();
    feed(&mut g, &stream(10, 2, 1), 1.0);
    assert!(g.has_shape());
    let mut bad = g.clone();
    bad.buf_w[0] = f64::NAN;
    assert!(!bad.has_shape());
    let mut bad = g.clone();
    bad.buf_w[0] = -1.0;
    assert!(!bad.has_shape());
    let mut bad = g.clone();
    bad.next_try = 0;
    assert!(!bad.has_shape());
}

/// The held-out test's evidence is spent over the tries: the `j`-th cut is
/// `delta_bic + 2 ln (j (j + 1))`, so the Bayes factors' thresholds are
/// `e^{delta_bic/2} j (j + 1)` and their levels by Ville's inequality sum
/// to `e^{−delta_bic/2}` over every try (review X1-6).
#[test]
fn the_held_out_cut_spends_its_level_over_the_tries() {
    let levels: f64 = (1..=100_000u32)
        .map(|j| (-0.5 * held_out_cut(10.0, j)).exp())
        .sum();
    assert!(
        levels < (-5.0f64).exp() && levels > 0.9999 * (-5.0f64).exp(),
        "{levels}"
    );
    assert_eq!(held_out_cut(10.0, 0), held_out_cut(10.0, 1));
    assert!((held_out_cut(10.0, 1) - (10.0 + 2.0 * 2f64.ln())).abs() < 1e-12);
    assert!(held_out_cut(10.0, 2) > held_out_cut(10.0, 1));
}

/// The bytes the model's state holds now ([`OnlineModel::grown_bytes`]): the
/// whole of it, not none and not a byte.
#[test]
fn grown_bytes_is_the_fixed_state_and_the_start_buffer() {
    let mut m = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Full)).unwrap();
    let fresh = m.grown_bytes().expect("held");
    assert!(fresh > 1);
    assert_eq!(fresh, m.cfg.fixed_bytes());
    for r in stream(10, 2, 3) {
        m.step(&r, &[], 1.0, 1.0);
    }
    let grown = m.grown_bytes().unwrap();
    assert_eq!(grown, m.cfg.fixed_bytes() + m.buffer_bytes());
    assert!(grown > fresh, "the start's buffer holds rows");
}

/// The pooled step adds each component's `g_j δ_j δ_jᵀ`, `g_j = (λ W_j / W_j')
/// (v_j / W')`, to a pool decayed once by `λ W / W'`: a component of no
/// weight that the row gives none takes no step and leaves no NaN where
/// `0/0` was, whichever component comes first, and a row of weight 0 leaves
/// the pool as it was.
#[test]
fn the_pooled_step_skips_components_the_row_gives_nothing() {
    let k = 2;
    let mut live = EwCovDiag::of(&EwCov::new(k));
    live.update(&[1.0, -2.0], 1.0, 2.0);
    live.update(&[3.0, 0.5], 1.0, 1.0);
    let empty = EwCovDiag::of(&EwCov::new(k));
    assert_eq!(empty.n_eff(), 0.0);
    let (lam, x) = (0.9, [2.0, 1.0]);
    let (n, v) = (live.n_eff(), 1.5);
    let c0 = vec![0.5, 0.25, 2.0];
    let want = {
        let after = lam * n + v;
        let a = lam * n / after;
        let g = (lam * n / (lam * n + v)) * (v / after);
        let d = [live.deviation(0, x[0]), live.deviation(1, x[1])];
        [
            a * c0[0] + g * d[0] * d[0],
            a * c0[1] + g * d[1] * d[0],
            a * c0[2] + g * d[1] * d[1],
        ]
    };
    for order in [[0usize, 1], [1, 0]] {
        let comps = [live.clone(), empty.clone()].map(|c| c).to_vec();
        let comps: Vec<_> = order.iter().map(|&i| comps[i].clone()).collect();
        let mut c = c0.clone();
        let take = |j: usize| if comps[j].n_eff() > 0.0 { v } else { 0.0 };
        pool(&mut c, &mut Vec::new(), &comps, &x, lam, take);
        for (g, w) in c.iter().zip(want) {
            assert!(
                g.is_finite() && (g - w).abs() <= 1e-14 * w.abs().max(1.0),
                "{order:?}: {g} vs {w}"
            );
        }
    }
    // A row that no component takes is the decay alone: the pool stays.
    let comps = vec![live.clone(), empty];
    let mut c = c0.clone();
    pool(&mut c, &mut Vec::new(), &comps, &x, lam, |_| 0.0);
    assert_eq!(c, c0);
    let none = vec![EwCovDiag::of(&EwCov::new(k))];
    let mut c = c0.clone();
    pool(&mut c, &mut Vec::new(), &none, &x, lam, |_| 0.0);
    assert_eq!(c, c0);
}

#[test]
fn reg_covar_scale_starts_at_small_return_scales() {
    let rows = stream(2_000, 2, 31);
    for cov in ALL {
        for sd in [1e-3, 1e-4] {
            let scaled: Vec<[f64; 2]> = rows.iter().map(|r| [r[0] * sd, r[1] * sd]).collect();
            let mut g = Gmm::new(GmmCfg::new(2, 2, cov)).unwrap();
            feed(&mut g, &scaled, 1.0);
            assert!(g.started(), "{cov:?} sd={sd}: failed to start");
            let floor = g.reg_floor().unwrap();
            assert_eq!(floor.len(), 2);
            assert!(floor.iter().all(|&f| f > 0.0 && f < 1e-6));
        }
    }
}

#[test]
fn reg_covar_scale_is_per_feature_power_of_two_equivariant() {
    let rows = stream(1_500, 2, 32);
    for cov in [
        GmmCovariance::Full,
        GmmCovariance::Diag,
        GmmCovariance::Tied,
    ] {
        let mut base = Gmm::new(GmmCfg::new(2, 2, cov)).unwrap();
        let base_reads: Vec<Option<GmmRead>> = rows
            .iter()
            .map(|r| {
                let rd = base.read(r);
                base.learn(r, 1.0, 1.0);
                rd
            })
            .collect();
        let base_floor = base.reg_floor().unwrap().to_vec();
        for (e0, e1) in [(-14i32, 14i32), (14, -14), (-12, -4)] {
            let (s0, s1) = (2f64.powi(e0), 2f64.powi(e1));
            let mut m = Gmm::new(GmmCfg::new(2, 2, cov)).unwrap();
            let log_jac = s0.ln() + s1.ln();
            for (t, r) in rows.iter().enumerate() {
                let x = [r[0] * s0, r[1] * s1];
                let rd = m.read(&x);
                m.learn(&x, 1.0, 1.0);
                match (&base_reads[t], &rd) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        assert_eq!(a.cluster, b.cluster, "{cov:?} ({e0},{e1}) row {t}");
                        assert!(
                            (a.resp[0] - b.resp[0]).abs() < 1e-12,
                            "{cov:?} ({e0},{e1}) row {t}"
                        );
                        assert!(
                            ((b.log_density + log_jac) - a.log_density).abs() < 1e-10,
                            "{cov:?} ({e0},{e1}) row {t}"
                        );
                    }
                    _ => panic!("{cov:?} ({e0},{e1}) start mismatch at row {t}"),
                }
            }
            let floor = m.reg_floor().unwrap();
            assert_eq!(floor[0], base_floor[0] * s0 * s0);
            assert_eq!(floor[1], base_floor[1] * s1 * s1);
        }
    }
    // Spherical: isotropic scaling by 2^-14 and 2^14.
    let mut base = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Spherical)).unwrap();
    let base_reads: Vec<Option<GmmRead>> = rows
        .iter()
        .map(|r| {
            let rd = base.read(r);
            base.learn(r, 1.0, 1.0);
            rd
        })
        .collect();
    for e in [-14i32, 14] {
        let s = 2f64.powi(e);
        let mut m = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Spherical)).unwrap();
        for (t, r) in rows.iter().enumerate() {
            let x = [r[0] * s, r[1] * s];
            let rd = m.read(&x);
            m.learn(&x, 1.0, 1.0);
            assert_eq!(
                base_reads[t].as_ref().map(|v| v.cluster),
                rd.as_ref().map(|v| v.cluster),
                "spherical 2^{e} row {t}"
            );
        }
        let floor = m.reg_floor().unwrap();
        assert_eq!(floor[0], floor[1]);
    }
}

#[test]
fn reg_covar_floor_damaged_state_is_refused() {
    let rows = stream(1_000, 2, 33);
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Full)).unwrap();
    feed(&mut g, &rows, 1.0);
    assert!(g.started());

    let mut bad = g.clone();
    bad.reg_floor.pop();
    assert!(Gmm::restore(&bad.state()).is_err());

    let mut zero = g.clone();
    zero.reg_floor[0] = 0.0;
    assert!(Gmm::restore(&zero.state()).is_err());
}
