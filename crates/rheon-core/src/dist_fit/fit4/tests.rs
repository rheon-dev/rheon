use super::super::johnson_su::{self, JsuFree as Jsu};
use super::super::nig::{self, NigFree as Nig};
use super::*;
use crate::EwDiag;

/// A family's quantiles on a fixed grid, shuffled by a seeded Fisher–Yates
/// permutation: a deterministic sample in a stationary order (a stride's
/// order puts one tail's rows first).
fn grid_sample(n: usize, ppf: impl Fn(f64) -> f64) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n).map(|k| ppf((k as f64 + 0.5) / n as f64)).collect();
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for i in (1..n).rev() {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = ((s >> 33) % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
    v
}

/// Learn each row as `dist_fit` does, with no decay and unit weights; the
/// fit, the moments, and the status after each row.
fn fit_rows<F: Family4>(rows: &[f64], floc: Option<f64>) -> (Fit4, EwDiag, Vec<Status>) {
    let mut f = EwDiag::new(1);
    let mut g = Fit4::new();
    let shift = floc.unwrap_or(0.0);
    let mut statuses = Vec::with_capacity(rows.len());
    for &v in rows {
        let x = v - shift;
        let w_before = f.n_eff();
        g.learn_moments(&f, x, 1.0, 1.0);
        f.update_one(x, 1.0, 1.0);
        if g.started() {
            g.learn::<F>(v, 1.0, w_before, floc.is_some());
        } else {
            g.try_start::<F>(v, 1.0, usize::MAX, &f, floc);
        }
        statuses.push(g.status::<F>(f.n_eff(), &f, floc.is_some()));
    }
    (g, f, statuses)
}

/// scipy's `(ξ, ln λ, γ, ln δ)` of a heavy, skewed Johnson's SU.
const JSU_TRUE: Theta = [1.0, std::f64::consts::LN_2, 0.5, 0.405_465_108_108_164_4];

/// [`JSU_TRUE`] in the stepped coordinates.
fn jsu_true_phi() -> Theta {
    let (lam, del) = (libm::exp(JSU_TRUE[1]), libm::exp(JSU_TRUE[3]));
    let om = JSU_TRUE[2] / del;
    let x = libm::exp(1.0 / (del * del));
    let mean = JSU_TRUE[0] - lam * libm::sqrt(x) * libm::sinh(om);
    let var = 0.5 * lam * lam * (x - 1.0) * (x * libm::cosh(2.0 * om) + 1.0);
    [mean, 0.5 * libm::log(var), om, JSU_TRUE[3]]
}

#[test]
fn solve_agrees_with_the_matrix() {
    let m: Mat = [
        [4.0, 1.0, 0.5, 0.1],
        [1.0, 3.0, 0.25, 0.2],
        [0.5, 0.25, 2.0, 0.3],
        [0.1, 0.2, 0.3, 1.5],
    ];
    let b = [1.0, -2.0, 0.5, 0.7];
    let x = solve(&m, &b, [true; 4]).unwrap();
    let flat: Vec<f64> = m.iter().flatten().copied().collect();
    let want = crate::oracle::solve(&flat, &b);
    for k in 0..4 {
        assert!((x[k] - want[k]).abs() < 1e-12, "{k}");
    }
    // A held coordinate is 0 and the rest solve their own block.
    let x = solve(&m, &b, [true, true, false, true]).unwrap();
    assert_eq!(x[2], 0.0);
    let back = mat_vec(&m, &x);
    for k in [0, 1, 3] {
        assert!((back[k] - b[k]).abs() < 1e-12, "{k}");
    }
}

#[test]
fn the_jsu_stepped_coordinates_map_to_scipys_and_back() {
    // `jsu_true_phi` inverts the map by the closed mean and variance.
    let th = Jsu::scipy(&jsu_true_phi());
    for k in 0..4 {
        assert!((th[k] - JSU_TRUE[k]).abs() < 1e-12, "{k}: {th:?}");
    }
    // The Jacobian against central differences, fitted and fixed location,
    // at a heavy tail and near the normal.
    for phi in [jsu_true_phi(), [0.3, -0.2, -0.4, 3.5], [0.0, 0.0, 0.0, 4.5]] {
        for (j, map) in [
            (Jsu::jacobian(&phi), Jsu::scipy as fn(&Theta) -> Theta),
            (
                johnson_su::JsuAtLoc::jacobian(&phi),
                johnson_su::JsuAtLoc::scipy as fn(&Theta) -> Theta,
            ),
        ] {
            for c in 0..4 {
                let h = 1e-6;
                let mut up = phi;
                let mut dn = phi;
                up[c] += h;
                dn[c] -= h;
                let (a, b) = (map(&up), map(&dn));
                for r in 0..4 {
                    let fd = (a[r] - b[r]) / (2.0 * h);
                    assert!(
                        (fd - j[r][c]).abs() < 1e-6 * fd.abs().max(1.0),
                        "{phi:?} {r} {c}: {fd} vs {}",
                        j[r][c]
                    );
                }
            }
        }
    }
}

#[test]
fn the_jsu_expected_information_is_the_scores_mean_outer_product() {
    // The quadrature in the stepped coordinates against a grid sample's
    // mean outer product of the scores there, at a heavy tail, a skewed
    // one and a light one near the normal; and against `Jᵀ I(θ) J` of
    // scipy's coordinates' own quadrature, where the tails are heavy enough
    // that the product does not cancel.
    for phi in [jsu_true_phi(), [0.0, 0.0, -0.5, 0.0], [0.5, 1.0, 0.4, 1.5]] {
        let th = Jsu::scipy(&phi);
        let rows = grid_sample(200_000, |p| johnson_su::ppf(p, &th));
        let mut acc = [0.0f64; 10];
        for &y in &rows {
            let (_, sc) = Jsu::eval(y, &phi).unwrap();
            for (a, v) in acc.iter_mut().zip(outer(&sc)) {
                *a += v / rows.len() as f64;
            }
        }
        let e = Jsu::info(&phi).unwrap();
        for k in 0..10 {
            assert!(
                (acc[k] - e[k]).abs() < 2e-3 * e[k].abs().max(1.0),
                "{phi:?} {k}: {} vs {}",
                acc[k],
                e[k]
            );
        }
        let i = full(&johnson_su::expected_info(&th));
        let j = Jsu::jacobian(&phi);
        let mut k = 0;
        for a in 0..4 {
            for b in a..4 {
                let v: f64 = (0..4)
                    .map(|r| (0..4).map(|c| j[r][a] * i[r][c] * j[c][b]).sum::<f64>())
                    .sum();
                assert!(
                    (v - e[k]).abs() < 1e-9 * v.abs().max(1.0),
                    "{phi:?} {a}{b}: {v} vs {}",
                    e[k]
                );
                k += 1;
            }
        }
    }
}

#[test]
fn a_grid_sample_of_a_johnson_su_is_recovered_and_identified() {
    let rows = grid_sample(4_000, |p| johnson_su::ppf(p, &JSU_TRUE));
    let (g, _, statuses) = fit_rows::<Jsu>(&rows, None);
    let th = g.natural::<Jsu>().unwrap();
    assert!((th[0] - JSU_TRUE[0]).abs() < 0.1, "ξ {}", th[0]);
    assert!((th[1] - JSU_TRUE[1]).abs() < 0.1, "ln λ {}", th[1]);
    assert!((th[2] - JSU_TRUE[2]).abs() < 0.1, "γ {}", th[2]);
    assert!((th[3] - JSU_TRUE[3]).abs() < 0.1, "ln δ {}", th[3]);
    assert_eq!(statuses.last(), Some(&Status::Identified));
}

#[test]
fn a_grid_sample_of_a_normal_leaves_the_jsu_shape_unidentified() {
    let rows = grid_sample(4_000, |p| 1.0 + 2.0 * crate::special::ndtri(p));
    let (g, f, statuses) = fit_rows::<Jsu>(&rows, None);
    assert_eq!(statuses.last(), Some(&Status::ShapeUnidentified));
    let lm = lm_statistic(&f, g.s3, g.s4, g.kappa, false);
    assert!(lm < LM_95, "LM {lm}");
}

/// A started fit on a heavy grid sample, for the threshold tests.
fn started_jsu() -> (Fit4, EwDiag, f64) {
    let rows = grid_sample(4_000, |p| johnson_su::ppf(p, &JSU_TRUE));
    let (g, f, _) = fit_rows::<Jsu>(&rows, None);
    (g, f, rows.len() as f64)
}

#[test]
fn the_trusted_share_must_be_at_least_a_half() {
    let (g, f, w) = started_jsu();
    let mut under = g.clone();
    under.fit.as_mut().unwrap().w_t = 0.49 * w;
    assert_eq!(under.status::<Jsu>(w, &f, false), Status::NotConverged);
    let mut over = g.clone();
    over.fit.as_mut().unwrap().w_t = 0.5 * w;
    // At s = ½ the statistic doubles against s = 1; this fit is well inside.
    assert_eq!(over.status::<Jsu>(w, &f, false), Status::Identified);
}

#[test]
fn the_decrement_is_judged_against_its_bound_from_both_sides() {
    // A trusted score set so its statistic is just under, then just over,
    // the bound: `(W/W_T²) Gᵀ I⁻¹ G = χ²₄(0.95)` at unit weights (Kish 1).
    let (g, f, w) = started_jsu();
    let st = g.fit.as_ref().unwrap();
    let dir = [0.3, -0.2, 0.5, 0.4];
    let x = solve(&full(&st.info), &dir, [true; 4]).unwrap();
    let unit = w / (st.w_t * st.w_t) * dot(&dir, &x);
    for (scale, want) in [(0.99, Status::Identified), (1.01, Status::NotConverged)] {
        let mut h = g.clone();
        let c = (scale * CHI2_95[3] / unit).sqrt();
        h.fit.as_mut().unwrap().g_t = dir.map(|v| c * v);
        assert_eq!(h.status::<Jsu>(w, &f, false), want, "{scale}");
    }
}

#[test]
fn the_tail_at_a_bound_is_held_only_while_the_score_points_out() {
    let th = [0.0, 0.0, 0.0, Jsu::HI];
    assert!(!free_at::<Jsu>(&th, &[0.0, 0.0, 0.0, 1.0], false)[3]);
    assert!(free_at::<Jsu>(&th, &[0.0, 0.0, 0.0, -1.0], false)[3]);
    let th = [0.0, 0.0, 0.0, Jsu::LO];
    assert!(!free_at::<Jsu>(&th, &[0.0, 0.0, 0.0, -1.0], false)[3]);
    assert!(free_at::<Jsu>(&th, &[0.0, 0.0, 0.0, 1.0], false)[3]);
    // Inside the box, and the location under floc.
    let th = [0.0, 0.0, 0.0, 0.5];
    assert_eq!(
        free_at::<Jsu>(&th, &[1.0; 4], true),
        [false, true, true, true]
    );
}

#[test]
fn the_score_test_of_the_normal_is_judged_from_both_sides() {
    // Moments whose statistic sits just under and just over 5.1384 at n
    // rows (Kish ratio 1/n): the skewness alone, then the kurtosis alone,
    // which counts only above the normal's.
    let mut m = EwDiag::new(1);
    for v in [-1.0, 1.0, -1.0, 1.0] {
        m.update_one(v, 1.0, 1.0);
    }
    let n = 1_000.0;
    for (scale, over) in [(0.99, false), (1.01, true)] {
        let s = (scale * LM_95 * 6.0 / n).sqrt();
        let lm = lm_statistic(&m, s, 3.0, 1.0 / n, false);
        assert_eq!(lm > LM_95, over, "skew {scale}: {lm}");
        let k = (scale * LM_95 * 24.0 / n).sqrt();
        let lm = lm_statistic(&m, 0.0, 3.0 + k, 1.0 / n, false);
        assert_eq!(lm > LM_95, over, "kurtosis {scale}: {lm}");
    }
    // A kurtosis below the normal's adds nothing.
    let lm = lm_statistic(&m, 0.0, 1.0, 1.0 / n, false);
    assert_eq!(lm, 0.0);
}

#[test]
fn the_score_test_under_a_fixed_location_reads_the_moments_about_it() {
    // A symmetric sample about its fixed location: the efficient skewness is
    // 0 and the kurtosis the raw moments', so the statistic equals the free
    // location's on the same centred sample.
    let rows = grid_sample(2_000, |p| johnson_su::ppf(p, &[0.0, 0.0, 0.0, 0.0]));
    let (g_free, f_free, _) = fit_rows::<Jsu>(&rows, None);
    let (g_fix, f_fix, _) = fit_rows::<Jsu>(&rows, Some(0.0));
    let a = lm_statistic(&f_free, g_free.s3, g_free.s4, g_free.kappa, false);
    let b = lm_statistic(&f_fix, g_fix.s3, g_fix.s4, g_fix.kappa, true);
    assert!((a - b).abs() < 1e-6 * a, "{a} vs {b}");
    assert!(a > LM_95);
}

/// The standardized moments against the central moments of the weighted
/// rows written out longhand, under decay and unequal weights; and a value
/// past `10⁷⁷`, whose fourth power overflows, leaves them finite and, once
/// it has decayed, back with a clean twin's.
#[test]
fn the_standardized_moments_are_their_definition_and_stay_finite() {
    let ys = grid_sample(300, |p| johnson_su::ppf(p, &JSU_TRUE));
    let lam = 0.98;
    let mut f = EwDiag::new(1);
    let mut g = Fit4::new();
    for (i, &y) in ys.iter().enumerate() {
        let w = 0.5 + (i % 3) as f64;
        g.learn_moments(&f, y, lam, w);
        f.update_one(y, lam, w);
    }
    let n = ys.len();
    let om: Vec<f64> = (0..n)
        .map(|i| (0.5 + (i % 3) as f64) * lam.powi((n - 1 - i) as i32))
        .collect();
    let w: f64 = om.iter().sum();
    let mean = om.iter().zip(&ys).map(|(o, y)| o * y).sum::<f64>() / w;
    let mom = |p: i32| {
        om.iter()
            .zip(&ys)
            .map(|(o, y)| o * (y - mean).powi(p))
            .sum::<f64>()
            / w
    };
    let (s3, s4) = (mom(3) / mom(2).powf(1.5), mom(4) / (mom(2) * mom(2)));
    assert!(
        (g.s3 - s3).abs() < 1e-10 * s3.abs().max(1.0),
        "{} {s3}",
        g.s3
    );
    assert!((g.s4 - s4).abs() < 1e-10 * s4, "{} {s4}", g.s4);
    let w2: f64 = om.iter().map(|o| o * o).sum();
    assert!((g.kappa - w2 / (w * w)).abs() < 1e-14);
    // The value's share of the fourth moment decays as `λᵏ 10³¹²`: at a
    // decay of 0.9 a row it is below the clean rows' after about 7,000.
    let lam = 0.9;
    let mut clean = (g.clone(), f.clone());
    g.learn_moments(&f, 1e78, lam, 1.0);
    f.update_one(1e78, lam, 1.0);
    assert!(g.s3.is_finite() && g.s4.is_finite(), "{} {}", g.s3, g.s4);
    clean.0.learn_moments(&clean.1, 0.0, lam, 1.0);
    clean.1.update_one(0.0, lam, 1.0);
    for k in 0..20_000 {
        let y = ys[k % n];
        g.learn_moments(&f, y, lam, 1.0);
        f.update_one(y, lam, 1.0);
        clean.0.learn_moments(&clean.1, y, lam, 1.0);
        clean.1.update_one(y, lam, 1.0);
    }
    assert!(
        (g.s4 - clean.0.s4).abs() < 1e-6 * clean.0.s4,
        "{} {}",
        g.s4,
        clean.0.s4
    );
}

#[test]
fn the_start_waits_for_the_normal_rejected_and_its_scale_pinned() {
    // While the score test does not reject the normal the rows are only
    // buffered; once it does, the start is the buffer's maximum, taken at
    // the first row whose own information pins `ln σ` to a standard error
    // of 1/4.
    let rows = grid_sample(2_000, |p| johnson_su::ppf(p, &JSU_TRUE));
    let mut f = EwDiag::new(1);
    let mut g = Fit4::new();
    let mut at = None;
    for (i, &v) in rows.iter().enumerate() {
        g.learn_moments(&f, v, 1.0, 1.0);
        f.update_one(v, 1.0, 1.0);
        let rejected = lm_statistic(&f, g.s3, g.s4, g.kappa, false) > LM_95;
        if g.try_start::<Jsu>(v, 1.0, usize::MAX, &f, None) {
            assert!(rejected);
            at = Some(i + 1);
            break;
        }
    }
    let row = at.expect("the start fires");
    let th = g.theta().unwrap();
    let mut grad = [0.0; 4];
    for &y in &rows[..row] {
        let (_, sc) = Jsu::eval(y, &th).unwrap();
        for k in 0..4 {
            grad[k] += sc[k];
        }
    }
    let info = Jsu::info(&th).unwrap();
    let free = free_at::<Jsu>(&th, &grad, false);
    let x = solve(&scaled(&full(&info), row as f64), &grad, free).unwrap();
    // at its maximum: the gain under 10⁻⁶ nats at the Kish count
    assert!(0.5 * dot(&grad, &x) <= 1e-6, "{}", dot(&grad, &x));
    let p = free.iter().filter(|f| **f).count();
    assert!(CHI2_95[p - 1] / row as f64 <= super::super::trusted::TRUST_RADIUS2);
    let col = solve(&full(&info), &[0.0, 1.0, 0.0, 0.0], free).unwrap();
    assert!(col[1] / row as f64 <= 1.0 / 16.0);
    assert_eq!(g.start, Start::default(), "the start frees its buffer");
}

#[test]
fn a_zero_weight_row_changes_nothing() {
    let (mut g, _, _) = started_jsu();
    let before = g.clone();
    let w_t = g.fit.as_ref().unwrap().w_t;
    g.learn::<Jsu>(0.37, 0.0, w_t, false);
    assert_eq!(g, before);
}

#[test]
fn the_sound_check_refuses_a_tail_outside_the_search() {
    let (mut g, _, _) = started_jsu();
    assert!(g.sound::<Jsu>());
    g.fit.as_mut().unwrap().theta[3] = Jsu::HI + 0.1;
    assert!(!g.sound::<Jsu>());
    g.fit.as_mut().unwrap().theta[3] = 0.0;
    g.fit.as_mut().unwrap().info[4] = f64::NAN;
    assert!(!g.sound::<Jsu>());
}

#[test]
fn the_trusted_score_tracks_the_exact_gradient_without_decay() {
    // `G_T W/W_T` against the exact gradient of the whole sample's log
    // likelihood at the fit, in the information's norm per row: the
    // transport's error is small beside the noise bound.
    let rows = grid_sample(3_000, |p| johnson_su::ppf(p, &JSU_TRUE));
    let (g, _, _) = fit_rows::<Jsu>(&rows, None);
    let st = g.fit.as_ref().unwrap();
    let w = rows.len() as f64;
    let mut exact = [0.0; 4];
    for &y in &rows {
        let (_, sc) = Jsu::eval(y, &st.theta).unwrap();
        for k in 0..4 {
            exact[k] += sc[k];
        }
    }
    let tracked = st.g_t.map(|v| v * w / st.w_t);
    let diff = [0, 1, 2, 3].map(|k| tracked[k] - exact[k]);
    let x = solve(&full(&st.info), &diff, [true; 4]).unwrap();
    let gap = dot(&diff, &x) / w;
    eprintln!("tracked {tracked:?} exact {exact:?} gap {gap}");
    assert!(gap < 0.3 * CHI2_95[3], "gap {gap}");
}

#[test]
fn a_far_move_re_anchors_and_a_near_one_does_not() {
    // The radius from both sides: a row that leaves the fit within 0.2 of
    // its anchor adds to the trusted sums; one past it restarts them.
    let (g, _, _) = started_jsu();
    let st = g.fit.as_ref().unwrap();
    let info = st.info;
    let dir = [0.0, 1.0, 0.0, 0.0];
    let unit = dot(&dir, &mat_vec(&full(&info), &dir));
    for (r2, restarted) in [(0.19, false), (0.21, true)] {
        let mut h = g.clone();
        let s = h.fit.as_mut().unwrap();
        // Put the anchor at that distance behind the fit along ln scale.
        let c = (r2 / unit).sqrt();
        s.anchor = s.theta;
        s.anchor[1] -= c;
        let before = s.w_t;
        // A row at the centre barely moves the fit.
        let y = johnson_su::ppf(0.5, &Jsu::scipy(&s.theta));
        h.learn::<Jsu>(y, 1e-9, 4_000.0, false);
        let s = h.fit.as_ref().unwrap();
        assert_eq!(s.w_t == 0.0, restarted, "{r2}: {} from {before}", s.w_t);
    }
}

/// The normal inverse Gaussian at scipy's `(a, b) = (1.5, 0.5)`, loc 1,
/// scale 2: `θ = (loc, ln scale, b, ln ζ)`, `ζ = √(a² − b²)`.
fn nig_true() -> Theta {
    [1.0, std::f64::consts::LN_2, 0.5, 0.5 * libm::log(2.0)]
}

#[test]
fn a_grid_sample_of_a_nig_is_recovered_and_identified() {
    crate::dist_fit::tests::assert_nig_quadrature();
    let truth = nig_true();
    let rows = grid_sample(4_000, |p| nig::ppf(p, &truth));
    let (g, _, statuses) = fit_rows::<Nig>(&rows, None);
    let th = g.natural::<Nig>().unwrap();
    let first = statuses.iter().position(|s| *s == Status::Identified);
    eprintln!("θ {th:?}, first identified {first:?}");
    for k in 0..4 {
        assert!(
            (th[k] - truth[k]).abs() < 0.15,
            "{k}: {} vs {}",
            th[k],
            truth[k]
        );
    }
    assert_eq!(statuses.last(), Some(&Status::Identified));
}

#[test]
fn the_nig_trusted_score_tracks_the_exact_gradient_without_decay() {
    crate::dist_fit::tests::assert_nig_quadrature();
    let truth = nig_true();
    let rows = grid_sample(3_000, |p| nig::ppf(p, &truth));
    let (g, _, _) = fit_rows::<Nig>(&rows, None);
    let st = g.fit.as_ref().unwrap();
    let w = rows.len() as f64;
    let mut exact = [0.0; 4];
    for &y in &rows {
        let (_, sc) = <Nig as Family4>::eval(y, &st.theta).unwrap();
        for k in 0..4 {
            exact[k] += sc[k];
        }
    }
    let tracked = st.g_t.map(|v| v * w / st.w_t);
    let diff = [0, 1, 2, 3].map(|k| tracked[k] - exact[k]);
    let x = solve(&full(&st.info), &diff, [true; 4]).unwrap();
    let gap = dot(&diff, &x) / w;
    eprintln!(
        "tracked {tracked:?} exact {exact:?} θ {:?} info {:?} w_t {} gap {gap}",
        st.theta, st.info, st.w_t
    );
    assert!(gap < 0.3 * CHI2_95[3], "gap {gap}");
}

#[test]
fn a_zero_weight_row_leaves_a_nig_fit_as_it_was() {
    crate::dist_fit::tests::assert_nig_quadrature();
    let rows = grid_sample(1_000, |p| nig::ppf(p, &nig_true()));
    let (mut g, _, _) = fit_rows::<Nig>(&rows, None);
    let before = g.clone();
    let w_t = g.fit.as_ref().unwrap().w_t;
    g.learn::<Nig>(0.37, 0.0, w_t, false);
    assert_eq!(g, before);
}

#[test]
fn the_nig_start_is_the_normals_variance_at_its_start_shape() {
    let th = Nig::natural(&Nig::start(1.0, 4.0).unwrap());
    let (a, b) = (libm::hypot(libm::exp(th[3]), th[2]), th[2]);
    let zeta = libm::exp(th[3]);
    let var = libm::exp(2.0 * th[1]) * a * a / (zeta * zeta * zeta);
    assert_eq!((th[0], b), (1.0, 0.0));
    assert!((var - 4.0).abs() < 1e-12, "{var}");
    assert_eq!(zeta, nig::ZETA_START);
}

/// A gap that leaves the rows before it any share from all of it to one
/// near the least doubles: the moments after it are those of the weighted
/// rows, written out longhand, and are 0 once a double cannot hold them.
/// `q^1.5` passed the largest double from a gap of 683 half-lives, which
/// left them infinite, and then not a number for good.
#[test]
fn the_standardized_moments_hold_across_a_gap_of_any_length() {
    let ys = [1.0, 4.0, 2.0, 3.0, 9.0];
    let mut past = 0;
    for halves in [0, 1, 100, 500, 682, 683, 700, 900, 1000, 1010, 1022, 1070] {
        let lam = f64::exp2(-f64::from(halves));
        for after in [2.0, 2.5] {
            let (mut f, mut g) = (EwDiag::new(1), Fit4::new());
            for (y, l) in ys
                .iter()
                .map(|y| (*y, 1.0))
                .chain([(after, lam), (after, 1.0)])
            {
                g.learn_moments(&f, y, l, 1.0);
                f.update_one(y, l, 1.0);
            }
            assert!(
                g.s3.is_finite() && g.s4.is_finite(),
                "{halves}: {} {}",
                g.s3,
                g.s4
            );
            // The rows after the gap stand at the mean but for `lam`.
            let w = 2.0 + 5.0 * lam;
            let mean = lam * ys.iter().map(|y| y - after).sum::<f64>() / w;
            let mom = |p: i32| {
                let old = ys.iter().map(|y| (y - after - mean).powi(p)).sum::<f64>();
                old + 2.0 / lam * (-mean).powi(p)
            };
            // Each over `lam / w`, the share of a row before the gap.
            let share = (lam / w).sqrt();
            let s3 = mom(3) / mom(2).powf(1.5) / share;
            let s4 = mom(4) / (mom(2) * mom(2)) / share / share;
            if s4.partial_cmp(&f64::MAX) != Some(std::cmp::Ordering::Less) {
                // Past a double: begun again, near 0.
                assert!(g.s3.abs() < 1.0 && g.s4 < 1.0, "{halves}: {}", g.s4);
                past += 1;
                continue;
            }
            assert!(
                (g.s3 - s3).abs() < 1e-9 * s4.sqrt(),
                "{halves}: {} {s3}",
                g.s3
            );
            assert!((g.s4 - s4).abs() < 1e-9 * s4, "{halves}: {} {s4}", g.s4);
        }
    }
    assert!((1..=6).contains(&past), "{past}");
}
