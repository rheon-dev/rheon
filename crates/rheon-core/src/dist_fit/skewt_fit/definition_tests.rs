//! The skewed t's row terms, its step and its standing against their
//! definitions, in the stepped coordinates `(loc, ln s, η, λ)`.

use super::*;

fn packed(m: &Mat) -> [f64; 10] {
    [
        m[0][0], m[0][1], m[0][2], m[0][3], m[1][1], m[1][2], m[1][3], m[2][2], m[2][3], m[3][3],
    ]
}

/// The score is the log density's derivative and the observed information
/// the score's, negated: by central differences, at rows on both sides of
/// the density's kink.
#[test]
#[allow(clippy::needless_range_loop)]
fn a_rows_score_and_observed_information_are_the_log_densitys_derivatives() {
    let theta = [0.3, -0.2, 0.15, 0.35];
    let h = 1e-5;
    for y in [-2.5, -0.4, 0.9, 3.0] {
        let e = eval(y, &theta).unwrap();
        let obs = full(&e.obs);
        for j in 0..4 {
            let (mut up, mut down) = (theta, theta);
            up[j] += h;
            down[j] -= h;
            let (u, d) = (eval(y, &up).unwrap(), eval(y, &down).unwrap());
            let g = (u.ll - d.ll) / (2.0 * h);
            assert!((e.g[j] - g).abs() < 1e-6 * g.abs().max(1.0), "y {y} g {j}");
            for i in 0..4 {
                let want = -(u.g[i] - d.g[i]) / (2.0 * h);
                assert!(
                    (obs[i][j] - want).abs() < 1e-6 * want.abs().max(1.0),
                    "y {y} obs {i}{j}: {} vs {want}",
                    obs[i][j]
                );
            }
        }
    }
}

/// The expected information is the mean of the score's outer product over
/// the density, by a midpoint sum.
#[test]
#[allow(clippy::needless_range_loop)]
fn the_expected_information_is_the_scores_mean_outer_product() {
    let theta = [0.3, -0.2, 0.15, 0.35];
    let mut sum = [[0.0; 4]; 4];
    let step = 0.004;
    for k in 0..60_000 {
        let y = 0.3 - 120.0 + (f64::from(k) + 0.5) * step;
        let e = eval(y, &theta).unwrap();
        let p = e.ll.exp() * step;
        for i in 0..4 {
            for j in 0..4 {
                sum[i][j] += p * e.g[i] * e.g[j];
            }
        }
    }
    let e = eval(0.0, &theta).unwrap();
    let at = info_at(1.0, &theta);
    for (i, (want, (got, again))) in packed(&sum).iter().zip(e.exp.iter().zip(&at)).enumerate() {
        let tol = 1e-4 * want.abs().max(1.0);
        assert!((got - want).abs() < tol, "{i}: {got} vs {want}");
        assert!((again - want).abs() < tol, "{i}: {again} vs {want}");
    }
}

/// A row whose terms are not all finite at the fit has none: a finite log
/// density is not enough.
#[test]
fn a_row_of_unbounded_information_has_no_terms() {
    // At a scale of e^-400 the density at the location is finite and the
    // location's information, 1/s², is not.
    let theta = [0.0, -400.0, 0.1, 0.0];
    let sh = Shape::new(0.1, 0.0);
    assert!(sh.log_density(0.0).is_finite());
    assert!(eval(0.0, &theta).is_none());
}

/// A started fit at `theta`, with no trusted sums.
fn at(theta: [f64; 4]) -> SkewTFit {
    let mut f = SkewTFit::new();
    f.fit = Some(SkewTState {
        theta,
        anchor: theta,
        g_t: [0.0; 4],
        c_t: [0.0; 10],
        w_t: 0.0,
    });
    f
}

/// A row moves the fit to the maximum of its own weighted log density less
/// the quadratic the rows before it make, at their weight and the
/// information at the fit: the gradient there is 0 in every coordinate not
/// held at a bound, and pushes out in each that is.
#[test]
fn a_row_is_stepped_to_the_maximum_of_its_density_and_the_prior() {
    let check = |theta0: [f64; 4], y: f64, w: f64, before: f64, fixed_loc: bool| {
        let mut f = at(theta0);
        f.learn(y, w, before, fixed_loc);
        let th = f.theta().unwrap();
        assert_ne!(th, theta0, "y {y}");
        if fixed_loc {
            assert_eq!(th[0], theta0[0]);
        }
        let h = full(&info_at(before, &theta0));
        let d = [0, 1, 2, 3].map(|k| th[k] - theta0[k]);
        let hd = mat_vec(&h, &d);
        let e = eval(y, &th).unwrap();
        let gr = [0, 1, 2, 3].map(|k| w * e.g[k] - hd[k]);
        let free = free_at(&th, &gr, fixed_loc);
        for k in 0..4 {
            assert!(
                !free[k] || gr[k] * gr[k] < 1e-10 * w * h[k][k],
                "from {theta0:?} y {y} w {w}: coordinate {k}, {} at {th:?}",
                gr[k]
            );
        }
        assert!(th[2] >= 0.0 && th[2] <= ETA_MAX && th[3].abs() <= LAM_MAX);
    };
    let start = [0.3, -0.2, 0.15, 0.35];
    // The last rows weigh half as much as all before them: a step there is
    // the row's own curvature as much as the prior's.
    let more = [[0.0, 0.5, 0.45, 0.6], [0.0, -1.0, 0.02, -0.3]];
    for theta0 in [start, [0.0; 4], [0.3, -0.2, 0.4, -0.9], more[0], more[1]] {
        for y in [-30.0, -6.0, -2.0, -0.7, 0.0, 0.2, 2.0, 7.0, 30.0] {
            let rows = [(1.0, 40.0, false), (2.5, 8.0, true), (1.0, 2.0, false)];
            for (w, before, fixed_loc) in rows {
                check(theta0, y, w, before, fixed_loc);
            }
        }
    }
    // A row five times the weight of all before it, far in the left tail:
    // the observed information is indefinite there, so the step falls back
    // on the expected.
    check([0.0; 4], -6.0, 5.0, 1.0, false);
}

/// A shape parameter is held where it sits on a bound and the gradient
/// pushes out of the box, or not at all; a fixed location is held.
#[test]
fn a_shape_on_a_bound_is_held_only_against_a_gradient_that_pushes_out() {
    for (eta, lam) in [(0.0, -LAM_MAX), (ETA_MAX, LAM_MAX), (0.2, 0.1)] {
        for g in [-1.0, 0.0, 1.0] {
            let free = free_at(&[0.0, 0.0, eta, lam], &[g; 4], false);
            let out = |v: f64, lo: f64, hi: f64| (v == lo && g <= 0.0) || (v == hi && g >= 0.0);
            assert_eq!(
                free,
                [
                    true,
                    true,
                    !out(eta, 0.0, ETA_MAX),
                    !out(lam, -LAM_MAX, LAM_MAX)
                ],
                "eta {eta} lam {lam} g {g}"
            );
        }
    }
    assert!(!free_at(&[0.0; 4], &[1.0; 4], true)[0]);
}

/// `ln P(y − h/2 < Y < y + h/2)` at `θ` from the density's own CDF.
fn bin_log(y: f64, th: &[f64; 4], h: f64) -> f64 {
    let s = ln_sd(th).exp();
    let sh = Shape::new(th[2], th[3]);
    let (lo, hi) = (
        sh.cdf_sf((y - 0.5 * h - th[0]) / s),
        sh.cdf_sf((y + 0.5 * h - th[0]) / s),
    );
    let p = if lo.0 < 0.5 { hi.0 - lo.0 } else { lo.1 - hi.1 };
    p.ln()
}

/// The derivative of [`bin_log`] in each coordinate, by central differences.
fn bin_score(y: f64, th: &[f64; 4], h: f64) -> [f64; 4] {
    [0, 1, 2, 3].map(|k| {
        let (mut up, mut down) = (*th, *th);
        up[k] += 1e-5;
        down[k] -= 1e-5;
        (bin_log(y, &up, h) - bin_log(y, &down, h)) / 2e-5
    })
}

/// A rounded row's log-likelihood is its bin's probability and its score the
/// derivative of that, bins across the density's kink included.
#[test]
fn a_rounded_rows_terms_are_its_bins_probability_and_derivative() {
    let th = [0.3, -0.2, 0.15, 0.35];
    let h = 0.8;
    for y in [-2.4, -0.8, 0.0, 0.8, 4.0] {
        let (ll, g) = eval_lattice(y, &th, h).unwrap();
        let want = bin_log(y, &th, h);
        assert!((ll - want).abs() < 1e-7, "y {y}: {ll} vs {want}");
        for (k, (got, want)) in g.iter().zip(bin_score(y, &th, h)).enumerate() {
            assert!(
                (got - want).abs() < 1e-5 * want.abs().max(1.0),
                "y {y} coordinate {k}: {got} vs {want}"
            );
        }
    }
}

/// The lattice's information is the bins' mean score outer product, over the
/// grid through the location and the one half a step off it.
#[test]
fn the_lattice_information_is_the_mean_over_two_grid_phases() {
    let th = [0.3, -0.2, 0.15, 0.35];
    let h = 0.8;
    let mut sum = [[0.0; 4]; 4];
    for phase in [0.0, 0.5] {
        for k in -400..=400 {
            let y = th[0] + (f64::from(k) + phase) * h;
            let p = 0.5 * bin_log(y, &th, h).exp();
            if p.is_nan() || p <= 1e-13 {
                continue;
            }
            let g = bin_score(y, &th, h);
            for i in 0..4 {
                for j in 0..4 {
                    sum[i][j] += p * g[i] * g[j];
                }
            }
        }
    }
    let got = info_lattice(&th, h).unwrap();
    for (i, (want, got)) in packed(&sum).iter().zip(&got).enumerate() {
        assert!(
            (got - want).abs() < 2e-3 * want.abs().max(1.0),
            "{i}: {got} vs {want}"
        );
    }
}

/// A rounded row moves the fit to the maximum of its bin's weighted log
/// probability less the prior's quadratic, at the lattice information. (The
/// scoring holds that information fixed, so a row that weighs much against
/// the rows before it can stop at its iteration cap short of the maximum:
/// these rows weigh little.)
#[test]
fn a_rounded_row_is_stepped_to_the_maximum_of_its_bin_and_the_prior() {
    let mut cases = Vec::new();
    for theta0 in [[0.3, -0.2, 0.15, 0.35], [0.0, 0.0, 0.0, 0.0]] {
        for y in [-4.0, -0.5, 0.0, 1.5, 5.0] {
            cases.push((theta0, y, 0.5, 1.0, 40.0, false));
            cases.push((theta0, y, 0.5, 2.5, 100.0, true));
        }
    }
    // Rows where a Fisher step overshoots, so it is halved.
    let steep = [0.3, -0.2, 0.4, -0.9];
    cases.push((steep, 7.0, 0.8, 1.0, 40.0, false));
    cases.push((steep, 30.0, 0.8, 1.0, 40.0, false));
    cases.push(([0.3, -0.2, 0.15, 0.35], -30.0, 0.3, 1.0, 40.0, false));
    for (theta0, y, h, w, before, fixed_loc) in cases {
        let mut f = at(theta0);
        f.learn_lattice(y, w, before, fixed_loc, h);
        let th = f.theta().unwrap();
        assert_ne!(th, theta0, "y {y}");
        if fixed_loc {
            assert_eq!(th[0], theta0[0]);
        }
        let prior = full(&info_lattice(&theta0, h).unwrap()).map(|r| r.map(|v| v * before));
        let hd = mat_vec(&prior, &[0, 1, 2, 3].map(|k| th[k] - theta0[k]));
        let e = eval_lattice(y, &th, h).unwrap().1;
        let gr = [0, 1, 2, 3].map(|k| w * e[k] - hd[k]);
        let free = free_at(&th, &gr, fixed_loc);
        for k in 0..4 {
            assert!(
                !free[k] || gr[k] * gr[k] < 1e-8 * w * prior[k][k],
                "from {theta0:?} y {y} w {w}: coordinate {k}, {} at {th:?}",
                gr[k]
            );
        }
        assert!(th[2] >= 0.0 && th[2] <= ETA_MAX && th[3].abs() <= LAM_MAX);
    }
}

/// Under a lattice the shape's Wald test is the continuous one's, read from
/// the lattice information by `crate::oracle`, from both sides of 5.1384;
/// and a fit whose trusted rows hold under half the weight is not converged.
#[test]
fn the_lattice_standing_is_judged_from_both_sides() {
    let theta = [0.0, 0.1, 0.15, 0.3];
    let h = 0.7;
    for fixed_loc in [false, true] {
        let i = full(&info_lattice(&theta, h).unwrap());
        let from = usize::from(fixed_loc);
        let flat: Vec<f64> = (from..4)
            .flat_map(|r| (from..4).map(move |c| i[r][c]))
            .collect();
        let n = 4 - from;
        let unit = |k: usize| {
            (0..n)
                .map(|r| f64::from(u8::from(r == k)))
                .collect::<Vec<_>>()
        };
        let ce = crate::oracle::solve(&flat, &unit(2 - from));
        let cl = crate::oracle::solve(&flat, &unit(3 - from));
        let (vee, vel, vll) = (
            ce[2 - from],
            0.5 * (ce[3 - from] + cl[2 - from]),
            cl[3 - from],
        );
        let (eta, lam) = (theta[2], theta[3]);
        let stat =
            (vll * eta * eta - 2.0 * vel * eta * lam + vee * lam * lam) / (vee * vll - vel * vel);
        let mut f = at(theta);
        for (k, want) in [
            (1.0 - 1e-9, TStatus::Identified),
            (1.0 + 1e-9, TStatus::ShapeUnidentified),
        ] {
            f.kappa = stat / WALD2_95 * k;
            f.fit.as_mut().unwrap().w_t = 100.0;
            assert_eq!(f.status_lattice(100.0, fixed_loc, h), want, "{k}");
        }
        f.fit.as_mut().unwrap().w_t = 49.0;
        assert_eq!(f.status_lattice(100.0, fixed_loc, h), TStatus::NotConverged);
    }
}

/// The start reads the same likelihood as the steps: the score, the
/// information, the shape's box, the guess and the precisions it pins, with
/// and without a lattice.
#[test]
fn the_starts_likelihood_is_the_fits_own() {
    let th = [0.3, -0.2, 0.15, 0.35];
    let h = 0.8;
    let (plain, lattice) = (SkewTLikelihood, SkewTLatticeLikelihood { h });
    for y in [-2.0, 0.1, 3.0] {
        let e = eval(y, &th).unwrap();
        assert_eq!(plain.ll_score(y, &th), Some((e.ll, e.g)));
        assert_eq!(lattice.ll_score(y, &th), eval_lattice(y, &th, h));
    }
    assert_eq!(plain.info(&th), Some(info_at(1.0, &th)));
    assert_eq!(lattice.info(&th), info_lattice(&th, h));
    for (lo, hi) in [plain.shape_box(), lattice.shape_box()] {
        assert_eq!(
            (lo[2], hi[2], lo[3], hi[3]),
            (0.0, ETA_MAX, -LAM_MAX, LAM_MAX)
        );
    }
    assert_eq!(plain.guess(1.5, 2.0), Some([1.5, libm::log(2.0), 0.0, 0.0]));
    assert_eq!(plain.guess(1.5, 0.0), None);
    assert_eq!(
        lattice.guess(1.5, 2.0),
        Some([1.5, libm::log(2.0), 0.0, 0.0])
    );
    // Under a lattice the scale starts no finer than a quarter step.
    assert_eq!(
        lattice.guess(1.5, 0.01),
        Some([1.5, libm::log(0.2), 0.0, 0.0])
    );
    for sd in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(lattice.guess(1.5, sd), None, "{sd}");
    }
    // Pinned: ln σ, by its gradient, and the skew.
    for dirs in [plain.pinned(&th), lattice.pinned(&th)] {
        assert_eq!(dirs.len(), 2);
        for k in 0..4 {
            let (mut up, mut down) = (th, th);
            up[k] += 1e-6;
            down[k] -= 1e-6;
            let want = (ln_sd(&up) - ln_sd(&down)) / 2e-6;
            assert!((dirs[0][k] - want).abs() < 1e-8, "{k}");
        }
        assert_eq!(dirs[1], [0.0, 0.0, 0.0, 1.0]);
    }
    // A score past the float range beside a finite density is refused: the
    // location's, at a scale below the normal doubles.
    let l = SkewTLikelihood;
    assert!(l.ll_score(0.0, &[0.0, -720.0, 0.1, 0.3]).is_none());
}

/// The box holds the shape to its ranges and, where it is fixed, the
/// location where it is.
#[test]
fn the_box_holds_the_shape_and_a_fixed_location() {
    let th = [0.7, -0.2, 0.15, 0.35];
    let inf = f64::INFINITY;
    assert_eq!(
        bounds(&th, false),
        ([-inf, -inf, 0.0, -LAM_MAX], [inf, inf, ETA_MAX, LAM_MAX])
    );
    assert_eq!(
        bounds(&th, true),
        ([0.7, -inf, 0.0, -LAM_MAX], [0.7, inf, ETA_MAX, LAM_MAX])
    );
}

/// A restored state is sound where each of its numbers is one a fit can
/// hold, and only there.
#[test]
fn a_restored_state_is_checked_number_by_number() {
    let mut good = at([0.0, 0.0, 0.1, 0.2]);
    good.kappa = 0.5;
    assert!(good.sound() && SkewTFit::new().sound());
    for (eta, lam) in [(0.0, -LAM_MAX), (ETA_MAX, LAM_MAX)] {
        let mut f = good.clone();
        f.fit.as_mut().unwrap().theta = [0.0, 0.0, eta, lam];
        f.fit.as_mut().unwrap().w_t = 0.0;
        assert!(f.sound(), "{eta} {lam}");
    }
    type Spoil = fn(&mut SkewTFit);
    let spoiled: [(&str, Spoil); 12] = [
        ("kappa below", |f| f.kappa = -0.1),
        ("kappa above", |f| f.kappa = 1.1),
        ("eta", |f| f.fit.as_mut().unwrap().theta[2] = -0.1),
        ("eta above", |f| {
            f.fit.as_mut().unwrap().theta[2] = ETA_MAX * (1.0 + 1e-12)
        }),
        ("lam below", |f| f.fit.as_mut().unwrap().theta[3] = -1.0),
        ("lam above", |f| f.fit.as_mut().unwrap().theta[3] = 1.0),
        ("weight below", |f| f.fit.as_mut().unwrap().w_t = -1.0),
        ("theta", |f| f.fit.as_mut().unwrap().theta[1] = f64::NAN),
        ("anchor", |f| {
            f.fit.as_mut().unwrap().anchor[1] = f64::INFINITY
        }),
        ("score", |f| f.fit.as_mut().unwrap().g_t[0] = f64::NAN),
        ("curvature", |f| f.fit.as_mut().unwrap().c_t[9] = f64::NAN),
        ("weight", |f| f.fit.as_mut().unwrap().w_t = f64::INFINITY),
    ];
    for (what, spoil) in spoiled {
        let mut f = good.clone();
        spoil(&mut f);
        assert!(!f.sound(), "{what}");
    }
}

/// Past the last bin walked, the information takes the tail's mass from the
/// distribution function and its score at one point a span: it stays within
/// 1.5 times the error measured against the sum over bins far into both
/// tails, at a location far from 0 and for heavy and lighter tails.
#[test]
fn the_lattice_informations_tails_are_completed() {
    #[rustfmt::skip]
    let cases = [
        ([40.0, -0.2, 0.15, 0.35], 0.2,
         [2e-5, 1e-4, 1e-4, 5e-5, 3e-4, 8e-3, 4e-4, 6e-2, 6e-3, 3e-4]),
        ([40.0, -0.2, 0.3, -0.5], 0.3,
         [2e-5, 1.1e-4, 2e-4, 5e-5, 2e-4, 8e-3, 3e-4, 5e-2, 3e-3, 2e-4]),
        ([-40.0, 0.4, 0.3, 0.8], 0.5,
         [1.1e-5, 5e-5, 1e-4, 1e-5, 1.5e-4, 8e-3, 2e-4, 6.5e-2, 2.1e-3, 3.2e-5]),
        ([40.0, -0.2, 0.45, 0.35], 0.8,
         [1e-6, 1.2e-5, 4e-5, 1e-5, 2e-5, 1.2e-3, 3e-5, 1e-2, 2e-4, 3e-5]),
    ];
    for (th, h, tol) in cases {
        let mut sum = [[0.0; 4]; 4];
        for phase in [0.0, 0.5] {
            for k in -20_000..=20_000 {
                let y = th[0] + (f64::from(k) + phase) * h;
                let p = 0.5 * bin_log(y, &th, h).exp();
                if p.is_nan() || p <= 1e-17 {
                    continue;
                }
                let g = bin_score(y, &th, h);
                for i in 0..4 {
                    for j in 0..4 {
                        sum[i][j] += p * g[i] * g[j];
                    }
                }
            }
        }
        let got = info_lattice(&th, h).unwrap();
        for (i, (want, got)) in packed(&sum).iter().zip(&got).enumerate() {
            let err = (got - want).abs() / want.abs().max(1.0);
            assert!(err < tol[i], "{th:?} h {h}: {i}: {got} vs {want}");
        }
    }
}

/// A rounded stream's fit starts from the rows buffered: not at the first,
/// later once they carry one, anchored where it starts with no sums.
#[test]
fn a_rounded_stream_starts_once_its_rows_carry_a_fit() {
    let h = 0.25;
    let mut f = SkewTFit::new();
    let row = |i: u32| {
        let u = (f64::from(i) * 0.618_034).fract();
        ((-(1.0 - u).ln()) + 0.3 * (f64::from(i) * 0.37).sin()) / h
    };
    assert!(!f.try_start_lattice(row(0).round() * h, 1.0, 64, None, h));
    assert!(f.theta().is_none());
    let started = (1..400).any(|i| f.try_start_lattice(row(i).round() * h, 1.0, 64, None, h));
    assert!(started);
    let st = f.fit.as_ref().unwrap();
    assert_eq!(st.anchor, st.theta);
    assert_eq!((st.g_t, st.c_t, st.w_t), ([0.0; 4], [0.0; 10], 0.0));
}

/// A rounded row taken into the trusted sums, by `trusted`'s scheme: the
/// curvature moves with the fit by the lattice information at the weight
/// before, the score by the mean curvature across the step.
#[test]
fn a_rounded_row_is_added_to_the_trusted_sums() {
    let (h, w, theta0) = (0.5, 2.0, [0.3, -0.2, 0.15, 0.35]);
    let mut f = at(theta0);
    let c_t = [4.0, 0.1, 0.0, 0.2, 3.0, 0.0, 0.1, 5.0, 0.3, 2.0];
    let g_t = [0.1, -0.2, 0.05, 0.3];
    {
        let st = f.fit.as_mut().unwrap();
        (st.c_t, st.g_t, st.w_t) = (c_t, g_t, 3.0);
    }
    f.learn_lattice(1.5, w, 1000.0, false, h);
    let st = f.fit.as_ref().unwrap();
    let th = st.theta;
    assert_ne!(th, theta0);
    assert_eq!(st.anchor, theta0);
    assert_eq!(st.w_t, 5.0);
    let (i_new, i_old) = (
        info_lattice(&th, h).unwrap(),
        info_lattice(&theta0, h).unwrap(),
    );
    let moved: [f64; 10] = std::array::from_fn(|k| c_t[k] + 3.0 * (i_new[k] - i_old[k]));
    let mid: [f64; 10] = std::array::from_fn(|k| 0.5 * (c_t[k] + moved[k]));
    let cd = mat_vec(&full(&mid), &[0, 1, 2, 3].map(|k| th[k] - theta0[k]));
    let score = eval_lattice(1.5, &th, h).unwrap().1;
    for k in 0..4 {
        let want = g_t[k] + w * score[k] - cd[k];
        assert!(
            (st.g_t[k] - want).abs() < 1e-9,
            "g {k}: {} {want}",
            st.g_t[k]
        );
    }
    for k in 0..10 {
        let want = moved[k] + w * i_new[k];
        assert!(
            (st.c_t[k] - want).abs() < 1e-9,
            "c {k}: {} {want}",
            st.c_t[k]
        );
    }
}

/// A row and the prior behind it, weighed in any unit, take the same step:
/// scaled by an even power of two, every product, quotient and root of the
/// step scales exactly, so the fit is the same to the bit.
#[test]
fn a_rows_step_does_not_depend_on_the_weights_unit() {
    let theta0 = [0.0, 0.0, 0.2, 0.3];
    let step = |w: f64| {
        let mut f = at(theta0);
        f.learn(-4.0, w, 40.0 * w, false);
        f.fit.unwrap().theta
    };
    let one = step(1.0);
    assert_ne!(one, theta0);
    for w in [2f64.powi(40), 2f64.powi(-40)] {
        assert_eq!(step(w).map(f64::to_bits), one.map(f64::to_bits), "w {w:e}");
    }
}

/// A rounded row and the prior behind it, weighed in any unit, take the same step:
/// scaled by an even power of two, every product, quotient and root of the
/// step scales exactly, so the fit is the same to the bit.
#[test]
fn a_rounded_rows_step_does_not_depend_on_the_weights_unit() {
    let theta0 = [0.0, 0.0, 0.2, 0.3];
    let step = |w: f64| {
        let mut f = at(theta0);
        f.learn_lattice(-4.0, w, 40.0 * w, false, 0.5);
        f.fit.unwrap().theta
    };
    let one = step(1.0);
    assert_ne!(one, theta0);
    for w in [2f64.powi(40), 2f64.powi(-40)] {
        assert_eq!(step(w).map(f64::to_bits), one.map(f64::to_bits), "w {w:e}");
    }
}
