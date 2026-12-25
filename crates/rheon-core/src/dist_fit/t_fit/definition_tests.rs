//! Student's t fit: a row's terms, its step, its standing and a restored
//! state's check against their definitions, in `(loc, ln scale, η)`.

use super::*;

fn packed(m: &Mat) -> [f64; 6] {
    [m[0][0], m[0][1], m[0][2], m[1][1], m[1][2], m[2][2]]
}

/// The score is the log density's derivative and the observed information
/// the score's, negated: by central differences.
#[test]
#[allow(clippy::needless_range_loop)]
fn a_rows_score_and_observed_information_are_the_log_densitys_derivatives() {
    let theta = [0.3, -0.2, 0.15];
    let h = 1e-5;
    for y in [-2.5, -0.4, 0.9, 3.0] {
        let e = eval(y, &theta).unwrap();
        let obs = full(&e.obs);
        for j in 0..3 {
            let (mut up, mut down) = (theta, theta);
            up[j] += h;
            down[j] -= h;
            let (u, d) = (eval(y, &up).unwrap(), eval(y, &down).unwrap());
            let g = (u.ll - d.ll) / (2.0 * h);
            assert!((e.g[j] - g).abs() < 1e-6 * g.abs().max(1.0), "y {y} g {j}");
            for i in 0..3 {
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
    let theta = [0.3, -0.2, 0.15];
    let mut sum = [[0.0; 3]; 3];
    let step = 0.004;
    for k in 0..60_000 {
        let y = 0.3 - 120.0 + (f64::from(k) + 0.5) * step;
        let e = eval(y, &theta).unwrap();
        let p = e.ll.exp() * step;
        for i in 0..3 {
            for j in 0..3 {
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
    let theta = [0.0, -400.0, 0.1];
    assert!(student_t::log_density(0.0, 0.1).is_finite());
    assert!(eval(0.0, &theta).is_none());
}

/// A started fit at `theta`, with no trusted sums.
fn at(theta: [f64; 3]) -> TFit {
    let mut f = TFit::new();
    f.fit = Some(TState {
        theta,
        anchor: theta,
        g_t: [0.0; 3],
        c_t: [0.0; 6],
        w_t: 0.0,
        info: None,
    });
    f
}

fn assert_stationary(th: &[f64; 3], gr: &[f64; 3], h: &Mat, w: f64, fixed: bool, tol: f64) {
    for k in 0..3 {
        let held = (k == 0 && fixed)
            || (k == 2 && ((th[2] <= 0.0 && gr[2] <= 0.0) || (th[2] >= ETA_MAX && gr[2] >= 0.0)));
        assert!(
            held || gr[k] * gr[k] < tol * w * h[k][k],
            "coordinate {k}: {} at {th:?}",
            gr[k]
        );
    }
    assert!(th[2] >= 0.0 && th[2] <= ETA_MAX, "{th:?}");
}

/// A row moves the fit to the maximum of its own weighted log density less
/// the quadratic the rows before it make, at their weight and the
/// information at the fit: the gradient there is 0 in every coordinate not
/// held at a bound.
#[test]
fn a_row_is_stepped_to_the_maximum_of_its_density_and_the_prior() {
    let check = |theta0: [f64; 3], y: f64, w: f64, before: f64, fixed_loc: bool| {
        let mut f = at(theta0);
        f.learn(y, w, before, fixed_loc);
        let th = f.theta().unwrap();
        assert_ne!(th, theta0, "y {y}");
        if fixed_loc {
            assert_eq!(th[0], theta0[0]);
        }
        let h = full(&info_at(before, &theta0));
        let hd = mat_vec(&h, &[0, 1, 2].map(|k| th[k] - theta0[k]));
        let e = eval(y, &th).unwrap();
        let gr = [0, 1, 2].map(|k| w * e.g[k] - hd[k]);
        assert_stationary(&th, &gr, &h, w, fixed_loc, 1e-10);
    };
    // The last rows weigh half as much as all before them.
    let (a, b) = ([0.3, -0.2, 0.15], [0.3, -0.2, 0.9]);
    for theta0 in [a, [0.0, 0.0, 0.0], b] {
        for y in [-30.0, -6.0, -2.0, -0.7, 0.0, 0.2, 2.0, 7.0, 30.0] {
            let rows = [(1.0, 40.0, false), (2.5, 8.0, true), (1.0, 2.0, false)];
            for (w, before, fixed_loc) in rows {
                check(theta0, y, w, before, fixed_loc);
            }
        }
    }
    // Rows many times the weight of all before them, where the observed
    // information is indefinite or the tail runs to its bound.
    check(a, -100.0, 5.0, 1.0, false);
    check(a, 0.0, 20.0, 1.0, false);
    check(b, -2.0, 5.0, 1.0, false);
    check(b, -100.0, 5.0, 1.0, false);
    check(a, 3.0, 2.0, 1.0, false);
}

/// `ln P(y − h/2 < Y < y + h/2)` at `θ` from the density's own CDF.
fn bin_log(y: f64, th: &[f64; 3], h: f64) -> f64 {
    let s = th[1].exp();
    let lo = student_t::cdf_sf((y - 0.5 * h - th[0]) / s, th[2]);
    let hi = student_t::cdf_sf((y + 0.5 * h - th[0]) / s, th[2]);
    let p = if lo.0 < 0.5 { hi.0 - lo.0 } else { lo.1 - hi.1 };
    p.ln()
}

fn bin_score(y: f64, th: &[f64; 3], h: f64) -> [f64; 3] {
    [0, 1, 2].map(|k| {
        let (mut up, mut down) = (*th, *th);
        up[k] += 1e-5;
        down[k] -= 1e-5;
        (bin_log(y, &up, h) - bin_log(y, &down, h)) / 2e-5
    })
}

/// A rounded row's log-likelihood is its bin's probability and its score the
/// derivative of that.
#[test]
fn a_rounded_rows_terms_are_its_bins_probability_and_derivative() {
    let th = [0.3, -0.2, 0.15];
    let h = 0.8;
    for (y, h) in [
        (-2.4, h),
        (-0.8, h),
        (0.0, h),
        (0.8, h),
        (4.0, h),
        (-6.0, 6.0),
        (7.0, 6.0),
    ] {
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
    let th = [0.3, -0.2, 0.15];
    let h = 0.8;
    let mut sum = [[0.0; 3]; 3];
    for phase in [0.0, 0.5] {
        for k in -400..=400 {
            let y = th[0] + (f64::from(k) + phase) * h;
            let p = 0.5 * bin_log(y, &th, h).exp();
            if p.is_nan() || p <= 1e-13 {
                continue;
            }
            let g = bin_score(y, &th, h);
            for i in 0..3 {
                for j in 0..3 {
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
/// probability less the prior's quadratic, at the lattice information, which
/// the state then keeps at the new fit. (The scoring holds its metric fixed,
/// so the rows here weigh little against those before them.)
#[test]
fn a_rounded_row_is_stepped_to_the_maximum_of_its_bin_and_the_prior() {
    let mut cases = Vec::new();
    for theta0 in [[0.3, -0.2, 0.15], [0.0, 0.0, 0.0]] {
        for y in [-4.0, -0.5, 0.0, 1.5, 5.0] {
            cases.push((theta0, y, 0.5, 1.0, 40.0, false));
            cases.push((theta0, y, 0.5, 2.5, 100.0, true));
        }
    }
    // Rows that weigh as much as those before them or more, and tails at
    // their bounds.
    let (a, b) = ([0.3, -0.2, 0.15], [0.3, -0.2, 0.9]);
    cases.push((a, -30.0, 2.0, 1.0, 40.0, false));
    cases.push((a, -6.0, 0.5, 2.5, 2.0, false));
    cases.push((a, 5.0, 0.5, 1.0, 2.0, false));
    cases.push((b, -30.0, 0.5, 2.5, 2.0, false));
    cases.push(([0.0, -1.0, 1.0], 1.5, 2.0, 5.0, 1.0, false));
    for (theta0, y, h, w, before, fixed_loc) in cases {
        let mut f = at(theta0);
        f.learn_lattice(y, w, before, fixed_loc, h);
        let st = f.fit.as_ref().unwrap();
        let th = st.theta;
        assert_ne!(th, theta0, "y {y}");
        if fixed_loc {
            assert_eq!(th[0], theta0[0]);
        }
        assert_eq!(st.info, info_lattice(&th, h), "y {y}");
        let prior = full(&info_lattice(&theta0, h).unwrap()).map(|r| r.map(|v| v * before));
        let hd = mat_vec(&prior, &[0, 1, 2].map(|k| th[k] - theta0[k]));
        let e = eval_lattice(y, &th, h).unwrap().1;
        let gr = [0, 1, 2].map(|k| w * e[k] - hd[k]);
        assert_stationary(&th, &gr, &prior, w, fixed_loc, 1e-8);
    }
}

/// `[I⁻¹]_ηη` over the fitted coordinates, by `crate::oracle`.
fn var_eta(info: &[f64; 6], fixed_loc: bool) -> f64 {
    let m = full(info);
    let from = usize::from(fixed_loc);
    let flat: Vec<f64> = (from..3)
        .flat_map(|r| (from..3).map(move |c| m[r][c]))
        .collect();
    let unit: Vec<f64> = (from..3).map(|r| f64::from(u8::from(r == 2))).collect();
    crate::oracle::solve(&flat, &unit)[2 - from]
}

/// The tail is identified where `η²` exceeds 2.7055 times its variance,
/// from both sides, with and without a lattice; a fit whose trusted rows
/// hold under half the weight is not converged.
#[test]
fn the_tails_standing_is_judged_from_both_sides() {
    let theta = [0.0, 0.1, 0.15];
    let h = 0.7;
    for fixed_loc in [false, true] {
        for (lattice, info) in [
            (false, info_at(1.0, &theta)),
            (true, info_lattice(&theta, h).unwrap()),
        ] {
            let stat = theta[2] * theta[2] / var_eta(&info, fixed_loc);
            let status = |f: &TFit| {
                if lattice {
                    f.status_lattice(100.0, fixed_loc, h)
                } else {
                    f.status(100.0, fixed_loc)
                }
            };
            let mut f = at(theta);
            for (k, want) in [
                (1.0 - 1e-9, TStatus::Identified),
                (1.0 + 1e-9, TStatus::ShapeUnidentified),
            ] {
                f.kappa = stat / WALD_95 * k;
                f.fit.as_mut().unwrap().w_t = 100.0;
                assert_eq!(status(&f), want, "lattice {lattice} {k}");
            }
            // A variance of 0 identifies nothing.
            f.kappa = 0.0;
            f.fit.as_mut().unwrap().w_t = 100.0;
            assert_eq!(status(&f), TStatus::ShapeUnidentified, "lattice {lattice}");
            f.kappa = stat / WALD_95 * (1.0 - 1e-9);
            f.fit.as_mut().unwrap().w_t = 49.0;
            assert_eq!(status(&f), TStatus::NotConverged);
        }
    }
    assert_eq!(TFit::new().status(1.0, false), TStatus::NotConverged);
    assert_eq!(
        TFit::new().status_lattice(1.0, false, h),
        TStatus::NotConverged
    );
}

/// A restored state is sound where each of its numbers is one a fit can
/// hold, and only there.
#[test]
fn a_restored_state_is_checked_number_by_number() {
    let mut good = at([0.0, 0.0, 0.5]);
    good.kappa = 0.5;
    assert!(good.sound(false) && good.sound(true));
    assert!(TFit::new().sound(false));
    for edge in [0.0, ETA_MAX] {
        let mut f = good.clone();
        f.fit.as_mut().unwrap().theta[2] = edge;
        assert!(f.sound(false), "eta {edge}");
    }
    type Spoil = fn(&mut TFit);
    let spoiled: [(&str, Spoil); 10] = [
        ("kappa below", |f| f.kappa = -0.1),
        ("kappa above", |f| f.kappa = 1.1),
        ("eta below", |f| f.fit.as_mut().unwrap().theta[2] = -0.1),
        ("eta above", |f| f.fit.as_mut().unwrap().theta[2] = 1.1),
        ("weight below", |f| f.fit.as_mut().unwrap().w_t = -1.0),
        ("theta", |f| f.fit.as_mut().unwrap().theta[0] = f64::NAN),
        ("anchor", |f| {
            f.fit.as_mut().unwrap().anchor[1] = f64::INFINITY
        }),
        ("score", |f| f.fit.as_mut().unwrap().g_t[0] = f64::NAN),
        ("curvature", |f| f.fit.as_mut().unwrap().c_t[5] = f64::NAN),
        ("weight", |f| f.fit.as_mut().unwrap().w_t = f64::INFINITY),
    ];
    for (what, spoil) in spoiled {
        let mut f = good.clone();
        spoil(&mut f);
        assert!(!f.sound(false), "{what}");
    }
    // The cached lattice information: only under a lattice, finite, its
    // diagonal not negative.
    let cached = |info: [f64; 6]| {
        let mut f = good.clone();
        f.fit.as_mut().unwrap().info = Some(info);
        f
    };
    let fine = [0.0, -1.0, -1.0, 0.0, -1.0, 0.0];
    assert!(cached(fine).sound(true));
    assert!(!cached(fine).sound(false));
    for k in [0, 3, 5] {
        let mut bad = fine;
        bad[k] = -1.0;
        assert!(!cached(bad).sound(true), "diagonal {k}");
    }
    let mut bad = fine;
    bad[1] = f64::NAN;
    assert!(!cached(bad).sound(true));
}

/// The start reads the same likelihood as the steps: the score, the
/// information, the tail's box, the guess and the precision it pins, with and
/// without a lattice.
#[test]
fn the_starts_likelihood_is_the_fits_own() {
    let th = [0.3, -0.2, 0.15];
    let h = 0.8;
    let (plain, lattice) = (TLikelihood, TLatticeLikelihood { h });
    for y in [-2.0, 0.1, 3.0] {
        let e = eval(y, &th).unwrap();
        assert_eq!(plain.ll_score(y, &th), Some((e.ll, e.g)));
        assert_eq!(lattice.ll_score(y, &th), eval_lattice(y, &th, h));
    }
    assert_eq!(plain.info(&th), Some(info_at(1.0, &th)));
    assert_eq!(lattice.info(&th), info_lattice(&th, h));
    for (lo, hi) in [plain.shape_box(), lattice.shape_box()] {
        assert_eq!((lo[2], hi[2]), (0.0, ETA_MAX));
    }
    assert_eq!(plain.guess(1.5, 2.0), Some([1.5, libm::log(2.0), 0.0]));
    assert_eq!(plain.guess(1.5, 0.0), None);
    assert_eq!(lattice.guess(1.5, 2.0), Some([1.5, libm::log(2.0), 0.0]));
    // Under a lattice the scale starts no finer than a quarter step.
    assert_eq!(lattice.guess(1.5, 0.01), Some([1.5, libm::log(0.2), 0.0]));
    for sd in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(lattice.guess(1.5, sd), None, "{sd}");
    }
    assert_eq!(plain.pinned(&th), [[0.0, 1.0, 0.0]]);
    assert_eq!(lattice.pinned(&th), [[0.0, 1.0, 0.0]]);
    let inf = f64::INFINITY;
    assert_eq!(bounds(&th, false), ([-inf, -inf, 0.0], [inf, inf, ETA_MAX]));
    assert_eq!(bounds(&th, true), ([0.3, -inf, 0.0], [0.3, inf, ETA_MAX]));
    // A score past the float range beside a finite density is refused: the
    // location's, at a scale below the normal doubles.
    assert!(plain.ll_score(1e-310, &[0.0, -720.0, 0.1]).is_none());
}

/// The reduced matrix over the free coordinates is solved only where it is
/// positive definite.
#[test]
fn the_solve_refuses_what_is_not_positive_definite() {
    let all = [true; 3];
    let m = [[4.0, 2.0, 0.0], [2.0, 3.0, 1.0], [0.0, 1.0, 2.0]];
    let got = chol_solve(&m, &[1.0, -1.0, 2.0], all).unwrap();
    let flat: Vec<f64> = m.iter().flatten().copied().collect();
    for (got, want) in got
        .iter()
        .zip(crate::oracle::solve(&flat, &[1.0, -1.0, 2.0]))
    {
        assert!((got - want).abs() < 1e-12, "{got} {want}");
    }
    let indefinite = [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert_eq!(chol_solve(&indefinite, &[1.0; 3], all), None);
    let mut infinite = m;
    infinite[0][0] = f64::INFINITY;
    assert_eq!(chol_solve(&infinite, &[1.0; 3], all), None);
}

/// Past the last bin walked, the information takes the tail's mass from the
/// distribution function and its score at one point a span: it stays within
/// twice the error measured against the sum over bins far into both tails,
/// at a location far from 0.
#[test]
fn the_lattice_informations_tails_are_completed() {
    #[rustfmt::skip]
    let cases = [
        ([40.0, -0.2, 0.15], 0.2, [2e-5, 4e-6, 1e-6, 1.2e-4, 6e-3, 5e-2]),
        ([40.0, -0.2, 0.3], 0.3, [2.6e-5, 4.2e-6, 8e-6, 9e-5, 8e-3, 6e-2]),
        ([-40.0, 0.4, 0.6], 0.5, [6e-5, 8e-6, 6e-6, 3e-4, 1.6e-2, 1e-1]),
        ([40.0, -0.2, 0.9], 0.8, [1.1e-5, 1.6e-6, 2.2e-6, 1.8e-5, 3.4e-3, 2.4e-2]),
    ];
    for (th, h, tol) in cases {
        let mut sum = [[0.0; 3]; 3];
        for phase in [0.0, 0.5] {
            for k in -20_000..=20_000 {
                let y = th[0] + (f64::from(k) + phase) * h;
                let p = 0.5 * bin_log(y, &th, h).exp();
                if p.is_nan() || p <= 1e-17 {
                    continue;
                }
                let g = bin_score(y, &th, h);
                for i in 0..3 {
                    for j in 0..3 {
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

/// A rounded row taken into the trusted sums, by `trusted`'s scheme: the
/// curvature moves with the fit by the lattice information at the weight
/// before, the score by the mean curvature across the step.
#[test]
fn a_rounded_row_is_added_to_the_trusted_sums() {
    let (h, w, theta0) = (0.5, 2.0, [0.3, -0.2, 0.15]);
    let mut f = at(theta0);
    let c_t = [4.0, 0.1, 0.0, 3.0, 0.1, 5.0];
    let g_t = [0.1, -0.2, 0.05];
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
    let moved: [f64; 6] = std::array::from_fn(|k| c_t[k] + 3.0 * (i_new[k] - i_old[k]));
    let mid: [f64; 6] = std::array::from_fn(|k| 0.5 * (c_t[k] + moved[k]));
    let cd = mat_vec(&full(&mid), &[0, 1, 2].map(|k| th[k] - theta0[k]));
    let score = eval_lattice(1.5, &th, h).unwrap().1;
    for k in 0..3 {
        let want = g_t[k] + w * score[k] - cd[k];
        assert!(
            (st.g_t[k] - want).abs() < 1e-9,
            "g {k}: {} {want}",
            st.g_t[k]
        );
    }
    for k in 0..6 {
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
    let theta0 = [0.0, 0.0, 0.2];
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
    let theta0 = [0.0, 0.0, 0.2];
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
