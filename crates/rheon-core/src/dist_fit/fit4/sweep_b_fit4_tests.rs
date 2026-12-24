//! Tests for surviving mutants of `fit4`: the four-parameter fit's row step
//! with and without a lattice, its start's likelihood and its verdict.

use super::super::johnson_su::JsuFree as Jsu;
use super::super::nig::NigFree as Nig;
use super::super::{DistFamily, DistFit, DistFitCfg};
use super::*;
use crate::{Decay, EwDiag, OnlineModel};

/// Central finite differences of `f` at `phi`.
fn gradient(phi: &Theta, f: impl Fn(&Theta) -> f64) -> [f64; 4] {
    std::array::from_fn(|k| {
        let eps = 1e-5;
        let (mut a, mut b) = (*phi, *phi);
        a[k] += eps;
        b[k] -= eps;
        (f(&a) - f(&b)) / (2.0 * eps)
    })
}

/// `ln(F(y + h/2) − F(y − h/2))` at `phi`, by the family's distribution
/// function, the upper tail by the survivals.
fn log_bin<F: Family4>(y: f64, h: f64, phi: &Theta) -> f64 {
    let nat = F::natural(phi);
    let (fa, sa) = F::cdf_sf_natural(y - 0.5 * h, &nat);
    let (fb, sb) = F::cdf_sf_natural(y + 0.5 * h, &nat);
    libm::log(if fa <= 0.5 { fb - fa } else { sa - sb })
}

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: {got} vs {want}"
    );
}

/// The skew and the tail are each held exactly while they sit on a bound
/// with the score pointing out of the box (or flat), and free everywhere
/// else; the location is free unless fixed.
#[test]
fn a_coordinate_is_held_on_a_bound_only_while_its_score_points_out() {
    fn check<F: Family4>() {
        for (coord, lo, hi) in [(2, -F::SKEW, F::SKEW), (3, F::LO, F::HI)] {
            for (at, g, free) in [
                (lo, -1.0, false),
                (lo, 0.0, false),
                (lo, 1.0, true),
                (hi, 1.0, false),
                (hi, 0.0, false),
                (hi, -1.0, true),
                (0.5 * (lo + hi), 1.0, true),
                (0.5 * (lo + hi), -1.0, true),
            ] {
                let mut theta = [0.0, 0.0, 0.0, 0.5 * (F::LO + F::HI)];
                let mut grad = [1.0, 1.0, 0.0, 0.0];
                theta[coord] = at;
                grad[coord] = g;
                for fixed in [false, true] {
                    let got = free_at::<F>(&theta, &grad, fixed);
                    let mut want = [!fixed, true, true, true];
                    want[coord] = free;
                    assert_eq!(got, want, "coord {coord} at {at}, score {g}");
                }
            }
        }
    }
    check::<Nig>();
    check::<Jsu>();
}

/// The moments `(m, s3, s4)` of the values `x`, unit weights.
fn moments(x: &[f64]) -> (EwDiag, f64, f64) {
    let mut m = EwDiag::new(1);
    for &v in x {
        m.update_one(v, 1.0, 1.0);
    }
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let c = |p: i32| x.iter().map(|v| (v - mean).powi(p)).sum::<f64>() / n;
    let (c2, c3, c4) = (c(2), c(3), c(4));
    (m, c3 / c2.powf(1.5), c4 / (c2 * c2))
}

/// Under a fixed location the test reads the raw moments `mₖ` of `y − floc`:
/// `S = (m₃ − 3 m₁ m₂)/m₂^{3/2}`, `K = m₄/m₂² − 3`, and
/// `LM = n (S²/6 + max(K, 0)²/24)` with `n = 1/κ`; without, the central ones.
#[test]
fn the_shape_test_reads_the_moments_about_floc() {
    let heavy: Vec<f64> = (0..60)
        .map(|i| {
            let u = (i as f64 + 0.5) / 60.0;
            0.8 + 1.5 * super::super::student_t::ppf(u, 0.25) + if u > 0.9 { 2.0 } else { 0.0 }
        })
        .collect();
    let flat: Vec<f64> = (0..60)
        .map(|i| 0.4 + 3.0 * (i as f64 + 0.5) / 60.0)
        .collect();
    for x in [&heavy, &flat] {
        let (m, s3, s4) = moments(x);
        let n = x.len() as f64;
        let raw = |p: i32| x.iter().map(|v| v.powi(p)).sum::<f64>() / n;
        let (m1, m2, m3, m4) = (raw(1), raw(2), raw(3), raw(4));
        let s = (m3 - 3.0 * m1 * m2) / m2.powf(1.5);
        let k = (m4 / (m2 * m2) - 3.0).max(0.0);
        let kappa = 1.0 / n;
        let fixed = n * (s * s / 6.0 + k * k / 24.0);
        close(lm_statistic(&m, s3, s4, kappa, true), fixed, 1e-10, "floc");
        let k = (s4 - 3.0).max(0.0);
        close(
            lm_statistic(&m, s3, s4, kappa, false),
            n * (s3 * s3 / 6.0 + k * k / 24.0),
            1e-10,
            "free",
        );
    }
}

/// A fit started at `theta`, with no rows in its trusted sums.
fn started_at<F: Family4>(theta: Theta) -> Fit4 {
    let mut g = Fit4::new();
    g.fit = Some(State4 {
        theta,
        info: F::info(&theta).unwrap(),
        anchor: theta,
        g_t: [0.0; 4],
        c_t: [0.0; 10],
        w_t: 0.0,
    });
    g
}

/// After a row of weight `w` the fit is at the maximum of
/// `w ln f(y; θ) − ½ λW (θ − θ₀)ᵀ I(θ₀) (θ − θ₀)`: its gradient there is
/// flat, by its own Newton decrement in the metric `(λW + w) I(θ₀)`.
fn assert_at_row_maximum<F: Family4>(
    theta0: Theta,
    theta1: Theta,
    score: [f64; 4],
    w: f64,
    w_before: f64,
    what: &str,
) {
    let i0 = full(&F::info(&theta0).unwrap());
    let d: [f64; 4] = std::array::from_fn(|k| theta1[k] - theta0[k]);
    let g: [f64; 4] = std::array::from_fn(|k| w * score[k] - w_before * dot(&i0[k], &d));
    // A coordinate on a bound of the box is a maximum there when the gradient
    // points out of it; the rest are flat.
    let held = [
        false,
        false,
        theta1[2].abs() >= F::SKEW && g[2] * theta1[2] >= 0.0,
        (theta1[3] <= F::LO && g[3] <= 0.0) || (theta1[3] >= F::HI && g[3] >= 0.0),
    ];
    let free: Vec<usize> = (0..4).filter(|&k| !held[k]).collect();
    let metric: Vec<f64> = free
        .iter()
        .flat_map(|&r| free.iter().map(move |&c| (r, c)))
        .map(|(r, c)| i0[r][c] * (w_before + w))
        .collect();
    let gr: Vec<f64> = free.iter().map(|&k| g[k]).collect();
    let step = crate::oracle::solve(&metric, &gr);
    let dec = step.iter().zip(&gr).map(|(a, b)| a * b).sum::<f64>();
    assert!(dec <= 1e-8 * w, "{what}: decrement {dec:e}, at {theta1:?}");
}

/// Rows `(y, weight, weight before)` whose maximum the fit's metric, its
/// information at the start, reaches within its iterations: light rows on a
/// history, a heavy row on an equally heavy one (the full step overshoots),
/// and weights of 1e-20.
const ROWS: [(f64, f64, f64); 6] = [
    (6.0, 2.0, 9.0),
    (-2.5, 2.0, 9.0),
    (3.0, 2.0, 9.0),
    (1.0, 1.0, 100.0),
    (3.0, 1e-20, 3e-20),
    (-2.5, 1e-20, 3e-20),
];

/// Heavy rows, per family: a full step overshoots many times over.
const NIG_HEAVY: [(f64, f64, f64); 3] = [
    (6.0, 30.0, 29.999999999),
    (3.0, 30.0, 40.0),
    (6.0, 1.0, 1.0),
];
const JSU_HEAVY: [(f64, f64, f64); 2] = [(-2.5, 30.0, 40.0), (-2.5, 1.0, 1.0)];

/// Where the rows' test fits start: moderately heavy tails and a skew.
const THETA0: Theta = [0.0, 0.0, 0.3, 0.2];

#[test]
fn a_rows_step_reaches_the_maximum_of_its_objective() {
    fn check<F: Family4>(what: &str, rows: &[(f64, f64, f64)]) {
        for &(y, w, w_before) in rows {
            let mut g = started_at::<F>(THETA0);
            g.learn::<F>(y, w, w_before, false);
            let t = g.theta().unwrap();
            let (_, score) = F::eval(y, &t).unwrap();
            assert_at_row_maximum::<F>(
                THETA0,
                t,
                score,
                w,
                w_before,
                &format!("{what} y={y} w={w}"),
            );
        }
    }
    check::<Nig>("nig", &[&ROWS[..], &NIG_HEAVY[..]].concat());
    check::<Jsu>("johnsonsu", &[&ROWS[..], &JSU_HEAVY[..]].concat());
}

/// The lattice row's objective takes `ln P_h(y; θ)` for the log density.
#[test]
fn a_lattice_rows_step_reaches_the_maximum_of_its_objective() {
    fn check<F: Family4>(what: &str, rows: &[(f64, f64, f64)]) {
        let h = 0.7;
        for &(y, w, w_before) in rows {
            let mut g = started_at::<F>(THETA0);
            g.learn_lattice::<F>(y, w, w_before, false, h);
            let t = g.theta().unwrap();
            let score = gradient(&t, |p| log_bin::<F>(y, h, p));
            assert_at_row_maximum::<F>(
                THETA0,
                t,
                score,
                w,
                w_before,
                &format!("{what} y={y} w={w}"),
            );
        }
    }
    check::<Nig>("nig", &[&ROWS[..], &NIG_HEAVY[..]].concat());
    check::<Jsu>("johnsonsu", &[&ROWS[..], &JSU_HEAVY[..]].concat());
}

/// The lattice log probability and score at `θ` are `ln(F(y + h/2) −
/// F(y − h/2))` and its gradient.
#[test]
fn a_lattice_bin_is_the_cdfs_difference_and_its_gradient() {
    fn check<F: Family4>(what: &str) {
        for h in [0.3, 0.7] {
            for y in [-2.0, 0.4, 3.0] {
                let (ll, g) = eval_lattice_4::<F>(y, &THETA0, h).unwrap();
                close(ll, log_bin::<F>(y, h, &THETA0), 1e-8, what);
                let want = gradient(&THETA0, |p| log_bin::<F>(y, h, p));
                for k in 0..4 {
                    close(g[k], want[k], 1e-7, what);
                }
            }
        }
    }
    check::<Nig>("nig");
    check::<Jsu>("johnsonsu");
}

/// [`info_lattice_4`] at `phi` against the phase average of the bins'
/// outer products, each bin's probability and score from the distribution
/// function (and each tail's score from the log density), independent of
/// the family's own scores.
fn check_info<F: Family4>(phi: Theta, h: f64) {
    let s = libm::exp(phi[1]);
    let nat = F::natural(&phi);
    let want = lattice::phase_avg_info::<4, 10>(
        phi[0],
        s,
        h,
        [0.0; 10],
        |y| {
            let ll = log_bin::<F>(y, h, &phi);
            ll.is_finite()
                .then(|| (ll, gradient(&phi, |p| log_bin::<F>(y, h, p))))
        },
        |x| F::cdf_sf_natural(x, &nat),
        |x| Some(gradient(&phi, |p| F::eval(x, p).unwrap().0)),
    )
    .unwrap();
    let got = info_lattice_4::<F>(&phi, h).unwrap();
    for k in 0..10 {
        close(got[k], want[k], 1e-4, &format!("info {k} at h={h}"));
    }
}

#[test]
fn the_lattice_information_is_the_phase_average_over_the_bins() {
    // Heavy tails: the mass past the bins, the super-bins', is not small.
    let heavy = [0.3, std::f64::consts::LN_2, 0.4, libm::log(0.3)];
    check_info::<Nig>(heavy, 0.7);
    check_info::<Jsu>([0.3, std::f64::consts::LN_2, 0.4, 0.0], 0.7);
    check_info::<Nig>([0.0, 0.0, 0.3, 0.2], 1.5);
}

/// The lattice information is taken from `h ≥ 0.15 σ` on, the continuous
/// one below it, at the boundary as well.
#[test]
fn the_lattice_information_starts_at_fine_ratio_times_the_scale() {
    for (phi1, s) in [(0.0, 1.0), (std::f64::consts::LN_2, 2.0)] {
        let phi = [0.0, phi1, 0.3, 0.2];
        assert_eq!(libm::exp(phi1), s);
        let cont = Nig::info(&phi).unwrap();
        let at = info_lattice_4::<Nig>(&phi, lattice::FINE_RATIO * s).unwrap();
        assert!(at != cont, "at the boundary it is the lattice's");
        check_info::<Nig>(phi, lattice::FINE_RATIO * s);
        let below = info_lattice_4::<Nig>(&phi, 0.9 * lattice::FINE_RATIO * s).unwrap();
        assert_eq!(below, cont);
        check_info::<Nig>(phi, 0.5 * s);
    }
}

/// The lattice start's weighted log likelihood and score are the weighted
/// sums of its rows' bins.
#[test]
fn the_lattice_starts_total_is_the_weighted_sum_of_its_bins() {
    fn check<F: Family4>(what: &str) {
        let h = 0.7;
        let rows = [[-2.0, 0.5], [0.4, 3.0], [3.0, 1.25]];
        let lik = Likelihood4Lattice::<F> {
            h,
            _marker: std::marker::PhantomData,
        };
        let (ll, g) = lik.total(&rows, &THETA0).unwrap();
        let sum = |p: &Theta| {
            rows.iter()
                .map(|r| r[1] * log_bin::<F>(r[0], h, p))
                .sum::<f64>()
        };
        close(ll, sum(&THETA0), 1e-10, what);
        let want = gradient(&THETA0, sum);
        for k in 0..4 {
            close(g[k], want[k], 1e-7, what);
        }
    }
    check::<Nig>("nig");
    check::<Jsu>("johnsonsu");
}

/// The lattice start's first guess takes a spread of at least `h/4`; a
/// spread that is no positive number gives none.
#[test]
fn the_lattice_starts_guess_has_at_least_a_quarter_step_of_spread() {
    let lik = Likelihood4Lattice::<Nig> {
        h: 2.0,
        _marker: std::marker::PhantomData,
    };
    for (sd, want) in [(0.1, 0.5), (0.49, 0.5), (0.5, 0.5), (3.0, 3.0)] {
        assert_eq!(lik.guess(1.5, sd), Nig::start(1.5, want * want), "sd {sd}");
    }
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(lik.guess(1.5, bad), None, "sd {bad}");
    }
}

/// Both likelihoods pin the log standard deviation's standard error, and
/// hold the skew's box edges and the tail's normal edge (and Johnson's SU's
/// heavy edge, not the NIG's) to be limits of the family.
#[test]
fn the_starts_pinned_coordinate_and_limit_edges() {
    fn check<F: Family4>(lo_is_limit: bool) {
        let exact = Likelihood4::<F>(std::marker::PhantomData);
        let lattice = Likelihood4Lattice::<F> {
            h: 0.5,
            _marker: std::marker::PhantomData,
        };
        let edges = vec![(2, true, true), (3, lo_is_limit, true)];
        assert_eq!(exact.limit_edges(), edges);
        assert_eq!(lattice.limit_edges(), edges);
        let pinned = vec![[0.0, 1.0, 0.0, 0.0]];
        assert_eq!(exact.pinned(&THETA0), pinned);
        assert_eq!(lattice.pinned(&THETA0), pinned);
    }
    check::<Nig>(false);
    check::<Jsu>(true);
}

/// Every sum and every buffered weight ages with the row's decay; the fit,
/// its anchor and its information do not.
#[test]
fn a_decay_ages_the_trusted_sums_and_the_buffered_weights() {
    let mut g = started_at::<Nig>(THETA0);
    let st = g.fit.as_mut().unwrap();
    st.g_t = [1.0, 2.0, 3.0, 4.0];
    st.c_t = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    st.w_t = 8.0;
    let before = st.clone();
    g.start.push(1.0, 4.0, usize::MAX);
    g.decay(0.5);
    let st = g.fit.as_ref().unwrap();
    assert_eq!(st.w_t, 4.0);
    assert_eq!(st.g_t, before.g_t.map(|v| 0.5 * v));
    assert_eq!(st.c_t, before.c_t.map(|v| 0.5 * v));
    assert_eq!(
        (st.theta, st.anchor, st.info),
        (before.theta, before.anchor, before.info)
    );
    assert_eq!(g.start.rows_slice()[0], [1.0, 2.0]);
}

/// A Kish ratio at which `lm_statistic` of `s3 = 0`, `s4 = 3 + k` is exactly
/// the test's 95% point, and the moments it takes.
fn kappa_at_the_bound() -> (EwDiag, f64, f64) {
    let mut m = EwDiag::new(1);
    for v in [-1.0, 1.0] {
        m.update_one(v, 1.0, 1.0);
    }
    for i in 1..1_000_000 {
        let k = f64::from(i) * 0.000_1 + 0.5;
        let kappa = (k * k / 24.0) / LM_95;
        if lm_statistic(&m, 0.0, 3.0 + k, kappa, false) == LM_95 {
            return (m, 3.0 + k, kappa);
        }
    }
    panic!("no exact value found");
}

/// The normal is rejected only above its 95% point, `LM > 5.1384`: at it the
/// shape is unidentified, the start is not taken, and above it both move.
#[test]
fn the_shape_is_identified_only_past_the_bound() {
    let (m, s4, kappa) = kappa_at_the_bound();
    let above = kappa * (1.0 - 1e-6);
    let mut g = Fit4::new();
    (g.s4, g.kappa) = (s4, kappa);
    assert_eq!(g.status::<Nig>(2.0, &m, false), Status::ShapeUnidentified);
    g.kappa = above;
    assert_eq!(g.status::<Nig>(2.0, &m, false), Status::NotConverged);

    // A buffer the start takes: a heavy sample of a NIG.
    let rows: Vec<f64> = (0..400)
        .map(|i| {
            let u = (((i * 149) % 400) as f64 + 0.5) / 400.0;
            super::super::nig::ppf(u, &[0.0, 0.0, 0.3, 0.0])
        })
        .collect();
    let buffered = |kappa: f64| {
        let mut g = Fit4::new();
        (g.s4, g.kappa) = (s4, kappa);
        for &y in &rows {
            g.start.push(y, 1.0, usize::MAX);
        }
        g
    };
    let mut at = buffered(kappa);
    assert!(!at.try_start::<Nig>(0.1, 1.0, usize::MAX, &m, None));
    assert!(buffered(above).try_start::<Nig>(0.1, 1.0, usize::MAX, &m, None));
    let mut at = buffered(kappa);
    assert!(!at.try_start_lattice::<Nig>(0.1, 1.0, usize::MAX, &m, None, 0.1));
    assert!(buffered(above).try_start_lattice::<Nig>(0.1, 1.0, usize::MAX, &m, None, 0.1));
}

/// A scale past the doubles, `e^710`, has no lattice information, though the
/// family's own map and continuous information stay finite there.
#[test]
fn a_scale_past_the_doubles_has_no_lattice_information() {
    let phi = [0.0, 710.0, 0.0, -1.0];
    assert!(Nig::info(&phi).is_some() && Jsu::info(&phi).is_some());
    assert_eq!(info_lattice_4::<Nig>(&phi, 1.0), None);
    assert_eq!(info_lattice_4::<Jsu>(&phi, 1.0), None);
}

/// A start's likelihood whose sum, of the log densities or of the scores,
/// passes the largest double is none.
#[test]
fn a_likelihood_whose_sum_overflows_is_none() {
    fn check<F: Family4>(what: &str) {
        // At a scale of `e^-230`: at the mode the log density (or the bin's
        // log probability) dwarfs the scores, one scale out the location's
        // score dwarfs it.
        let theta = [0.0, -230.0, 0.0, 0.0];
        for y in [0.0, libm::exp(-230.0)] {
            let h = 1e-3 * libm::exp(theta[1]);
            for lattice_h in [None, Some(h)] {
                let (l, g) = match lattice_h {
                    None => F::eval(y, &theta).unwrap(),
                    Some(h) => eval_lattice_4::<F>(y, &theta, h).unwrap(),
                };
                let top = g.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let (big, small) = (top.max(l.abs()), top.min(l.abs()));
                assert!(big > 2.0 * small, "{what}: ll {l}, scores {g:?}");
                // One of the two overflows at this weight, not both.
                let w = f64::MAX / (0.6 * big);
                let rows = [[y, w]];
                let total = match lattice_h {
                    None => Likelihood4::<F>(std::marker::PhantomData).total(&rows, &theta),
                    Some(h) => Likelihood4Lattice::<F> {
                        h,
                        _marker: std::marker::PhantomData,
                    }
                    .total(&rows, &theta),
                };
                assert_eq!(total, None, "{what} y={y} {lattice_h:?}");
            }
        }
    }
    check::<Nig>("nig");
    check::<Jsu>("johnsonsu");
}

/// Under a fixed location the shape's moments are still those of the rows
/// about their own mean: the skewness `c₃/c₂^{3/2}` and the kurtosis
/// `c₄/c₂²`, which a shift of the rows does not move.
#[test]
fn the_moments_under_floc_are_the_rows_own_central_moments() {
    let floc = 1.5;
    // Skewed rows, well off `floc`.
    let ys: Vec<f64> = (0..50)
        .map(|i| 4.0 - libm::log(1.0 - (f64::from(i * 7 % 50) + 0.5) / 50.0))
        .collect();
    let n = ys.len() as f64;
    let mean = ys.iter().sum::<f64>() / n;
    let c = |p: i32| ys.iter().map(|y| (y - mean).powi(p)).sum::<f64>() / n;
    for family in [DistFamily::JohnsonSu, DistFamily::Nig] {
        let mut m = DistFit::new(DistFitCfg {
            n_targets: 1,
            family,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: 0.0,
            quantiles: vec![0.5],
            es_levels: vec![],
            floc: Some(floc),
            max_state_bytes: None,
            resolution: None,
        })
        .unwrap();
        for &y in &ys {
            m.step(&[], &[Some(y)], 1.0, 1.0);
        }
        let g = match family {
            DistFamily::JohnsonSu => &m.jsu[0],
            _ => &m.nig[0],
        };
        close(g.s3, c(3) / c(2).powf(1.5), 1e-10, "skewness");
        close(g.s4, c(4) / (c(2) * c(2)), 1e-10, "kurtosis");
    }
}

/// A row's log density and scores, as each likelihood gives them: the
/// family's at the row, and without a step the bin's probability.
#[test]
fn a_rows_log_likelihood_is_the_familys_at_the_row() {
    fn check<F: Family4>() {
        let h = 0.7;
        for y in [-2.0, 0.4, 3.0] {
            let exact = Likelihood4::<F>(std::marker::PhantomData);
            assert_eq!(exact.ll_score(y, &THETA0), F::eval(y, &THETA0));
            let lattice = Likelihood4Lattice::<F> {
                h,
                _marker: std::marker::PhantomData,
            };
            let (ll, g) = lattice.ll_score(y, &THETA0).unwrap();
            close(ll, log_bin::<F>(y, h, &THETA0), 1e-8, "bin");
            let want = gradient(&THETA0, |p| log_bin::<F>(y, h, p));
            for k in 0..4 {
                close(g[k], want[k], 1e-5, "bin score");
            }
        }
    }
    check::<Nig>();
    check::<Jsu>();
}

/// A fit of one row has a Kish ratio of exactly 1 and its saved state loads.
#[test]
fn a_fit_of_one_row_is_saved_and_loaded() {
    for family in [DistFamily::JohnsonSu, DistFamily::Nig] {
        let mut m = DistFit::new(DistFitCfg {
            n_targets: 1,
            family,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: 0.0,
            quantiles: vec![0.5],
            es_levels: vec![],
            floc: None,
            max_state_bytes: None,
            resolution: None,
        })
        .unwrap();
        m.step(&[], &[Some(1.0)], 1.0, 1.0);
        let g = match family {
            DistFamily::JohnsonSu => &m.jsu[0],
            _ => &m.nig[0],
        };
        assert_eq!(g.kappa, 1.0);
        assert!(DistFit::restore(&m.state()).is_ok(), "{family:?}");
    }
}

/// A row's objective scales with its weight and the weight before it alike, so
/// its step depends only on their ratio.
#[test]
fn a_rows_step_is_the_same_at_any_scale_of_the_weights() {
    fn check<F: Family4>() {
        for (y, w, w_before) in [(3.0, 2.0, 9.0), (-2.5, 2.0, 9.0), (1.0, 1.0, 100.0)] {
            for scale in [1e-9, 1e9] {
                for h in [None, Some(0.7)] {
                    let step = |k: f64| {
                        let mut g = started_at::<F>(THETA0);
                        match h {
                            None => g.learn::<F>(y, k * w, k * w_before, false),
                            Some(h) => g.learn_lattice::<F>(y, k * w, k * w_before, false, h),
                        }
                        g.theta().unwrap()
                    };
                    let (plain, scaled) = (step(1.0), step(scale));
                    for i in 0..4 {
                        close(scaled[i], plain[i], 1e-6, "theta");
                    }
                }
            }
        }
    }
    check::<Nig>();
    check::<Jsu>();
}
