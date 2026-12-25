use super::*;
use crate::{GarchVol, oracle};

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

pub(super) fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// A realistic (A)DCC stream of standardized residuals, `n` rows after
/// 1,000 discarded: `k` series, every target correlation `rho`, the truth
/// `(a, b, g)`, innovations `L_t x_t` with `x` standard normal (or a
/// Student-t of `nu` degrees of freedom at unit variance), `L_t` the
/// Cholesky factor of `R_t`. `N` is held at the independent-normal orthant
/// value scaled by the target, which keeps the truth's intercept positive
/// definite at these parameters.
fn adcc_stream(
    k: usize,
    n: usize,
    theta: [f64; 3],
    rho: f64,
    nu: Option<f64>,
    seed: u64,
) -> Vec<Vec<f64>> {
    let mut s = seed;
    let kk = k * k;
    let mut qbar = vec![rho; kk];
    for i in 0..k {
        qbar[i * k + i] = 1.0;
    }
    let nbar: Vec<f64> = qbar.iter().map(|v| 0.5 * v).collect();
    let (a, b, g) = (theta[0], theta[1], theta[2]);
    let mut q = qbar.clone();
    let mut out = Vec::with_capacity(n);
    let mut l = vec![0.0; kk];
    for t in 0..n + 1000 {
        let mut r = vec![0.0; kk];
        for i in 0..k {
            for j in 0..k {
                r[i * k + j] = q[i * k + j] / (q[i * k + i] * q[j * k + j]).sqrt();
            }
        }
        assert!(mat::cholesky(&r, k, &mut l));
        let scale = match nu {
            Some(nu) => {
                let chi: f64 = (0..nu as usize).map(|_| normal(&mut s).powi(2)).sum();
                ((nu - 2.0) / chi).sqrt()
            }
            None => 1.0,
        };
        let x: Vec<f64> = (0..k).map(|_| normal(&mut s) * scale).collect();
        let z: Vec<f64> = (0..k)
            .map(|i| (0..=i).map(|j| l[i * k + j] * x[j]).sum())
            .collect();
        let neg: Vec<f64> = z.iter().map(|v| v.min(0.0)).collect();
        for i in 0..k {
            for j in 0..k {
                let ij = i * k + j;
                q[ij] = (1.0 - a - b) * qbar[ij] - g * nbar[ij]
                    + a * z[i] * z[j]
                    + g * neg[i] * neg[j]
                    + b * q[ij];
            }
        }
        if t >= 1000 {
            out.push(z);
        }
    }
    out
}

/// Each series of `z` scaled by its own GARCH(1,1) at `(0.05, 0.08, 0.9)`:
/// returns whose margins have a variance process to identify.
fn garch_returns(z: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = z[0].len();
    let mut v = vec![1.0; k];
    let mut e = vec![0.0_f64; k];
    z.iter()
        .map(|zt| {
            for i in 0..k {
                v[i] = 0.05 + 0.08 * e[i] * e[i] + 0.9 * v[i];
                e[i] = v[i].sqrt() * zt[i];
            }
            e.clone()
        })
        .collect()
}

pub(super) fn cfg(k: usize, asymmetric: bool, params: Option<Vec<f64>>) -> DccCfg {
    DccCfg {
        n_targets: k,
        asymmetric,
        margins: None,
        params,
        decay: Decay::Halflife(f64::INFINITY),
        warm_rows: DCC_WARM_ROWS,
        warm_span: None,
        min_weight: 0.0,
        max_state_bytes: None,
        adaptive_start: false,
    }
}

pub(super) fn ys(z: &[f64]) -> Vec<Option<f64>> {
    z.iter().map(|v| Some(*v)).collect()
}

fn run(m: &mut Dcc, rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|z| m.step(&[], &ys(z), 1.0, 1.0).pred)
        .collect()
}

/// The recursion of the module docs written longhand, from the targets of
/// the start's rows, with the running means after it, against the model's
/// reported correlations and log-densities: DCC and ADCC with given
/// parameters on a realistic stream.
#[test]
fn the_reported_correlation_is_the_recursion_written_longhand() {
    for (asym, params) in [(false, vec![0.05, 0.9]), (true, vec![0.03, 0.93, 0.03])] {
        let k = 3;
        let rows = adcc_stream(
            k,
            1200,
            [0.03, 0.93, if asym { 0.03 } else { 0.0 }],
            0.5,
            None,
            7,
        );
        let mut m = Dcc::new(cfg(k, asym, Some(params.clone()))).unwrap();
        let got = run(&mut m, &rows);
        // longhand
        let n0 = DCC_WARM_ROWS;
        let mean = |f: &dyn Fn(&[f64], usize, usize) -> f64, upto: usize| -> Vec<f64> {
            let mut out = vec![0.0; k * k];
            for i in 0..k {
                for j in 0..k {
                    out[i * k + j] =
                        rows[..upto].iter().map(|z| f(z, i, j)).sum::<f64>() / upto as f64;
                }
            }
            out
        };
        let zz = |z: &[f64], i: usize, j: usize| z[i] * z[j];
        let nn = |z: &[f64], i: usize, j: usize| z[i].min(0.0) * z[j].min(0.0);
        let (qb0, nb0) = (mean(&zz, n0), mean(&nn, n0));
        let g = if asym { params[2] } else { 0.0 };
        let step = |q: &mut Vec<f64>, z: &[f64], qb: &[f64], nb: &[f64]| {
            let old = q.clone();
            for i in 0..k {
                for j in 0..k {
                    let ij = i * k + j;
                    q[ij] = (1.0 - params[0] - params[1]) * qb[ij] - g * nb[ij]
                        + params[0] * z[i] * z[j]
                        + g * z[i].min(0.0) * z[j].min(0.0)
                        + params[1] * old[ij];
                }
            }
        };
        let mut q = qb0.clone();
        for z in &rows[..n0] {
            step(&mut q, z, &qb0, &nb0);
        }
        for t in n0..rows.len() {
            let r: Vec<f64> = (0..k * k)
                .map(|ij| q[ij] / (q[(ij / k) * k + ij / k] * q[(ij % k) * k + ij % k]).sqrt())
                .collect();
            let mut at = 0;
            for i in 0..k {
                for j in (i + 1)..k {
                    assert!((got[t][at] - r[i * k + j]).abs() < 1e-12, "row {t}");
                    at += 1;
                }
            }
            let dens = oracle::gaussian_log_density(&r, &rows[t]);
            assert!(
                (got[t][at] - dens).abs() < 1e-10,
                "row {t}: {} {dens}",
                got[t][at]
            );
            let (qb, nb) = (mean(&zz, t + 1), mean(&nn, t + 1));
            step(&mut q, &rows[t], &qb, &nb);
        }
        // nothing before the start
        assert!(got[..n0].iter().all(|r| r.iter().all(|v| v.is_nan())));
        // the given parameters, inside the set, stand as given
        assert_eq!(m.coefficients(), params);
    }
}

/// Out of sample: a row's value moves no report at or before it.
#[test]
fn a_rows_value_moves_no_report_up_to_it() {
    let rows = adcc_stream(2, 900, [0.04, 0.92, 0.0], 0.4, None, 3);
    let mut a = Dcc::new(cfg(2, false, None)).unwrap();
    let base = run(&mut a, &rows);
    let mut moved = rows.clone();
    moved[700][0] += 5.0;
    let mut b = Dcc::new(cfg(2, false, None)).unwrap();
    let other = run(&mut b, &moved);
    let bits = |r: &[f64]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for t in 0..700 {
        assert_eq!(bits(&base[t][..1]), bits(&other[t][..1]));
    }
    assert_eq!(base[700][0].to_bits(), other[700][0].to_bits());
    assert_ne!(base[700][1].to_bits(), other[700][1].to_bits());
    assert_ne!(base[701][0].to_bits(), other[701][0].to_bits());
}

/// The start's batch fit is a maximum of the likelihood over the set: the
/// buffer's likelihood computed by faer's Gaussian density (`crate::oracle`,
/// which shares nothing with the model's Cholesky) is no higher at any
/// feasible point a small step away.
#[test]
fn the_start_fit_maximizes_the_likelihood() {
    for (asym, seed) in [(false, 11), (true, 12)] {
        let k = 3;
        let rows = adcc_stream(
            k,
            2000,
            [0.04, 0.92, if asym { 0.04 } else { 0.0 }],
            0.5,
            None,
            seed,
        );
        let z: Vec<f64> = rows.iter().flatten().copied().collect();
        let w = vec![1.0; rows.len()];
        let kk = k * k;
        let mut qbar = vec![0.0; kk];
        let mut nbar = vec![0.0; if asym { kk } else { 0 }];
        for (t, zt) in rows.iter().enumerate() {
            update_targets(&mut qbar, &mut nbar, zt, 1.0 / (t + 1) as f64, k);
        }
        let mut work = Vec::new();
        let dlt = if asym {
            region::delta(&qbar, &nbar, k, &mut work).unwrap()
        } else {
            0.0
        };
        let p = if asym { 3 } else { 2 };
        let r = fit::Rows {
            z: &z,
            stride: k,
            w: &w,
            k,
            qbar: &qbar,
            nbar: &nbar,
        };
        let got = crate::scratch::with_borrow_mut(&WORK, |wk| fit::fit(&r, p, dlt, wk)).unwrap();
        assert!(got.sound() && got.identified(1), "{got:?}");
        let lik = |th: &[f64]| -> f64 {
            let mut q = qbar.clone();
            let mut s = 0.0;
            for zt in &rows {
                let rr: Vec<f64> = (0..kk)
                    .map(|ij| q[ij] / (q[(ij / k) * k + ij / k] * q[(ij % k) * k + ij % k]).sqrt())
                    .collect();
                s += oracle::gaussian_log_density(&rr, zt);
                advance(th, &qbar, &nbar, zt, k, &mut q, &mut []);
            }
            s
        };
        let best = lik(&got.theta);
        let c = fit::coefs(p, dlt);
        for i in 0..p {
            for h in [1e-4, -1e-4] {
                let mut th = got.theta.clone();
                th[i] += h;
                let s: f64 = c.iter().zip(&th).map(|(a, b)| a * b).sum();
                if th.iter().all(|v| *v >= 0.0) && s <= PERSISTENCE_CAP {
                    assert!(lik(&th) <= best + 1e-9, "{i} {h}: {} > {best}", lik(&th));
                }
            }
        }
        // and near the truth, on 2,000 rows
        assert!(
            (got.theta[0] - 0.04).abs() < 0.03 && (got.theta[1] - 0.92).abs() < 0.06,
            "{got:?}"
        );
    }
}

/// The online estimate on a realistic stream, normal and Student-t(6)
/// innovations: inside the set at every row, `Q` positive definite, and
/// at 20,000 rows near the truth (the Python oracle tests hold it to the
/// batch fit's standard errors).
#[test]
fn the_online_estimate_stays_in_the_set_and_finds_the_truth() {
    for (asym, nu, seed) in [(false, None, 21), (true, None, 22), (true, Some(6.0), 23)] {
        let k = 3;
        let truth = [0.04, 0.92, if asym { 0.04 } else { 0.0 }];
        let rows = adcc_stream(k, 20000, truth, 0.5, nu, seed);
        let mut m = Dcc::new(cfg(k, asym, None)).unwrap();
        for z in &rows {
            m.step(&[], &ys(z), 1.0, 1.0);
            if m.started() {
                assert!(m.persistence() <= PERSISTENCE_CAP + 1e-15);
                assert!(m.coefficients().iter().all(|v| *v >= 0.0));
            }
        }
        let th = m.coefficients();
        assert!((th[0] - truth[0]).abs() < 0.015, "{th:?}");
        assert!((th[1] - truth[1]).abs() < 0.03, "{th:?}");
        if asym {
            assert!((th[2] - truth[2]).abs() < 0.03, "{th:?}");
        }
        assert_eq!(m.repairs(), 0);
        assert!(m.start_sound());
    }
}

/// Given parameters the targets leave outside the set are projected back
/// at every row, and return once the targets do: `Q` stays positive
/// definite. Both sides of the cap at the call.
#[test]
fn given_parameters_are_held_in_the_set() {
    let k = 2;
    // g large enough that a + b + δ g passes the cap on these targets
    let rows = adcc_stream(k, 1500, [0.03, 0.93, 0.03], 0.3, None, 5);
    let mut m = Dcc::new(cfg(k, true, Some(vec![0.03, 0.9, 0.5]))).unwrap();
    for z in &rows {
        let was = m.started();
        let out = m.step(&[], &ys(z), 1.0, 1.0);
        if was {
            assert!(m.persistence() <= PERSISTENCE_CAP + 1e-15);
            assert!(out.pred[0].is_finite());
        }
    }
    let th = m.coefficients();
    assert!(th[2] < 0.5, "{th:?}");
    assert!((m.persistence() - PERSISTENCE_CAP).abs() < 1e-12);
    assert_eq!(m.repairs(), 0);
    // the call: a + b at the cap and past it
    assert!(
        cfg(2, false, Some(vec![0.5, PERSISTENCE_CAP - 0.5]))
            .validate()
            .is_ok()
    );
    let past = cfg(2, false, Some(vec![0.5, PERSISTENCE_CAP - 0.5 + 1e-12])).validate();
    assert!(past.unwrap_err().contains("alpha + beta must be at most"));
    assert!(
        cfg(2, true, Some(vec![0.1, 0.8]))
            .validate()
            .unwrap_err()
            .contains("must hold 3")
    );
    assert!(cfg(2, false, Some(vec![-0.1, 0.8])).validate().is_err());
}

/// The asymmetric model with `g` given as 0 is the symmetric one, to the
/// bit.
#[test]
fn adcc_at_g_zero_is_dcc() {
    let rows = adcc_stream(3, 800, [0.05, 0.9, 0.0], 0.5, None, 9);
    let mut a = Dcc::new(cfg(3, false, Some(vec![0.05, 0.9]))).unwrap();
    let mut b = Dcc::new(cfg(3, true, Some(vec![0.05, 0.9, 0.0]))).unwrap();
    for z in &rows {
        let (x, y) = (a.step(&[], &ys(z), 1.0, 1.0), b.step(&[], &ys(z), 1.0, 1.0));
        assert_eq!(
            x.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            y.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

/// The start fires on its row, not one before, at any `warm_rows` from 1
/// (0 refused): with the parameters given there is nothing to identify. The
/// floor `min_weight` either side.
#[test]
fn the_start_and_the_floor_hold_at_their_edges() {
    let rows = adcc_stream(2, 200, [0.04, 0.92, 0.0], 0.4, None, 4);
    // one row's `Q̄` is singular for two series: the start waits for two,
    // the condition and not a floor
    for (start, first) in [(1, 2), (2, 2), (37, 37)] {
        let mut c = cfg(2, false, Some(vec![0.05, 0.9]));
        c.warm_rows = start;
        let mut m = Dcc::new(c.clone()).unwrap();
        let out = run(&mut m, &rows);
        assert!(out[first - 1][0].is_nan(), "{start}");
        assert!(out[first][0].is_finite(), "{start}");
    }
    let mut c = cfg(2, false, None);
    c.warm_rows = 0;
    assert!(
        c.validate()
            .unwrap_err()
            .contains("warm_rows must be at least 1")
    );
    c.warm_rows = 1;
    assert!(c.validate().is_ok());
    // min_weight: the row whose weight before it is the floor reports, the
    // one before it does not
    let mut c = cfg(2, false, Some(vec![0.05, 0.9]));
    c.warm_rows = 50;
    c.min_weight = 60.0;
    let mut m = Dcc::new(c).unwrap();
    let out = run(&mut m, &rows);
    assert!(out[59].iter().all(|v| v.is_nan()));
    assert!(out[60][0].is_finite());
}

/// `Q̄` from `n` rows of iid normal residuals, `k` series, as the start forms
/// it (unit weights, the running mean).
fn qbar_of(k: usize, n: usize, s: &mut u64) -> Vec<f64> {
    let mut qbar = vec![0.0; k * k];
    for t in 0..n {
        let z: Vec<f64> = (0..k).map(|_| normal(s)).collect();
        update_targets(&mut qbar, &mut [], &z, 1.0 / (t + 1) as f64, k);
    }
    qbar
}

/// The start's target is judged by its conditioning, not by the sign of a
/// rounded 0 (review W13, A1). `Q̄` of fewer rows than series is singular,
/// and its last pivot is an exact 0 computed with rounding: refused on
/// every seed, where `s > 0` once passed some (k = 4, two rows). One row
/// more spans, and is taken on every seed. With the parameters given and
/// `warm_rows = 1` the start tries at 1, 2, 4 and 8 rows, keeping the
/// buffer while it lacks rank, so the first report is at the first of
/// those that holds `k` rows: k = 5 and 8 once cycled at 1, 2 and 4 rows
/// for ever, or started on a rank-4 target. Two series the same, with
/// random values (where the pivot is a rounded 0, not the true 0 of ±1),
/// never start.
#[test]
fn a_target_short_of_rank_is_refused_whatever_its_rounding() {
    let mut s = 7;
    for k in [2usize, 4, 8] {
        let mut l = vec![0.0; k * k];
        for _ in 0..300 {
            let short = qbar_of(k, k - 1, &mut s);
            assert!(!mat::definite(&short, k, &mut l), "{k}: {short:?}");
            let full = qbar_of(k, k, &mut s);
            assert!(mat::definite(&full, k, &mut l), "{k}: {full:?}");
        }
    }
    for k in [2usize, 4, 5, 8] {
        for seed in 0..40u64 {
            let mut s = 1000 + seed;
            let rows: Vec<Vec<f64>> = (0..40)
                .map(|_| (0..k).map(|_| normal(&mut s)).collect())
                .collect();
            let mut c = cfg(k, false, Some(vec![0.05, 0.9]));
            c.warm_rows = 1;
            let mut m = Dcc::new(c).unwrap();
            let out = run(&mut m, &rows);
            let first = out.iter().position(|p| p[0].is_finite());
            assert_eq!(first, Some(k.next_power_of_two()), "{k} {seed}");
        }
    }
    let mut s = 3;
    for params in [None, Some(vec![0.05, 0.9])] {
        let mut c = cfg(3, false, params);
        c.warm_rows = 20;
        let mut m = Dcc::new(c).unwrap();
        for _ in 0..600 {
            let (x, y) = (normal(&mut s), normal(&mut s));
            let out = m.step(&[], &ys(&[x, y, x]), 1.0, 1.0);
            assert!(out.pred[0].is_nan());
        }
        assert!(!m.started() && m.no_effect());
    }
}

/// Identification, the condition and not a count of rows: on a realistic
/// stream the start's likelihood-ratio statistic is far past its cut and
/// the fit is stepped from at the start's row; on a stream of constant
/// correlation (no dynamics to find, a realistic null) the fit is withheld,
/// the start keeps its rows and waits for twice them at each try, and
/// nothing is reported, for DCC and ADCC alike.
#[test]
fn a_start_reports_only_a_recursion_its_rows_identify() {
    for asym in [false, true] {
        let rows = adcc_stream(
            3,
            2000,
            [0.04, 0.92, if asym { 0.04 } else { 0.0 }],
            0.5,
            None,
            31,
        );
        let mut m = Dcc::new(cfg(3, asym, None)).unwrap();
        let out = run(&mut m, &rows);
        let first = out.iter().position(|p| p[0].is_finite()).unwrap();
        assert!(
            first >= DCC_WARM_ROWS
                && first % DCC_WARM_ROWS == 0
                && (first / DCC_WARM_ROWS).is_power_of_two(),
            "{asym}: started at {first}"
        );
        assert!(out[..first].iter().all(|p| p[0].is_nan()));
        assert!(out[first..].iter().all(|p| p[0].is_finite()));
        assert!(
            m.start_lr() > fit::lr_cut(m.cfg().n_params(), m.refits() + 1),
            "{}",
            m.start_lr()
        );
        assert!(m.start_sound() && !m.no_effect());
        // the null: every target correlation 0.5, held
        for seed in [1u64, 2, 3] {
            let null = adcc_stream(3, 4000, [0.0, 0.0, 0.0], 0.5, None, seed);
            let mut c = cfg(3, asym, None);
            c.warm_rows = 300;
            let mut m = Dcc::new(c).unwrap();
            let mut waits = 0;
            for (t, z) in null.iter().enumerate() {
                let out = m.step(&[], &ys(z), 1.0, 1.0);
                assert!(out.pred[0].is_nan(), "{asym} {seed} {t}");
                waits += usize::from(m.no_effect());
            }
            assert!(!m.started() && m.no_effect() && m.coefficients()[0].is_nan());
            assert!(
                m.start_lr() < fit::lr_cut(m.cfg().n_params(), m.refits()),
                "{}",
                m.start_lr()
            );
            // tried at 300, 600, 1,200 and 2,400 rows, the buffer kept
            assert_eq!((m.refits(), m.dropped()), (4, 0), "{asym} {seed}");
            assert_eq!(m.stage.rows(m.cfg()), 4000);
            assert!(waits > 3600);
        }
    }
}

/// Both sides of each cut: the likelihood-ratio statistic at its cut
/// identifies and a hair under it does not, for two and three parameters;
/// the projected step's gain at `10⁻⁶` nats is sound and a hair over it is
/// not; a statistic that is not a number identifies nothing, and an
/// information that is not definite neither.
#[test]
fn each_cut_holds_on_both_sides() {
    for (p, cut) in [(2, fit::lr_cut(2, 1)), (3, fit::lr_cut(3, 1))] {
        let at =
            |lr: f64, gain: f64, definite: bool, max_se: f64, intercept_rel_se: f64| fit::Fit {
                theta: vec![0.05; p],
                gain,
                lr,
                definite,
                max_se,
                intercept_rel_se,
                bw_max_se: max_se,
                bw_feedback_rel_se: 0.2,
                bw_intercept_rel_se: intercept_rel_se,
                feedback: true,
                iterations: 1,
            };
        assert!(at(cut, 0.0, true, 0.05, 0.5).identified(1));
        assert!(!at(cut.next_down(), 0.0, true, 0.05, 0.5).identified(1));
        assert!(!at(f64::NAN, 0.0, true, 0.05, 0.5).identified(1));
        assert!(!at(cut * 2.0, 0.0, false, 0.05, 0.5).identified(1));
        // the level spent: the first try's cut does not open the second's
        assert!(!at(cut, 0.0, true, 0.05, 0.5).identified(2));
        assert!(at(fit::lr_cut(p, 2), 0.0, true, 0.05, 0.5).identified(2));
        assert!(at(cut, fit::SOUND_GAIN, true, 0.05, 0.5).sound());
        assert!(!at(cut, fit::SOUND_GAIN.next_up(), true, 0.05, 0.5).sound());
        // the given start's gate, each cut on both sides
        let on = at(cut, 0.0, true, fit::PARAM_SE_CUT, fit::INTERCEPT_REL_SE_CUT);
        assert!(on.se_identified());
        let mut past = on.clone();
        past.max_se = fit::PARAM_SE_CUT.next_up();
        assert!(!past.se_identified());
        let mut past = on.clone();
        past.intercept_rel_se = fit::INTERCEPT_REL_SE_CUT.next_up();
        assert!(!past.se_identified());
        let mut none = on.clone();
        none.feedback = false;
        assert!(!none.se_identified());
        // the default start's sandwich gate, each of its three cuts on both
        // sides (review 584, M4-11)
        let mut on = at(cut, 0.0, true, 1.0, 1e9);
        on.bw_max_se = fit::ADAPTIVE_PARAM_SE_CUT;
        on.bw_feedback_rel_se = fit::ADAPTIVE_FEEDBACK_REL_SE_CUT;
        on.bw_intercept_rel_se = fit::ADAPTIVE_INTERCEPT_REL_SE_CUT;
        assert!(on.adaptive_se_identified() && !on.se_identified());
        for i in 0..3 {
            let mut f = on.clone();
            let v = [
                &mut f.bw_max_se,
                &mut f.bw_feedback_rel_se,
                &mut f.bw_intercept_rel_se,
            ];
            *v[i] = v[i].next_up();
            assert!(!f.adaptive_se_identified(), "{i}");
            for bad in [f64::NAN, f64::INFINITY] {
                let mut f = on.clone();
                *[
                    &mut f.bw_max_se,
                    &mut f.bw_feedback_rel_se,
                    &mut f.bw_intercept_rel_se,
                ][i] = bad;
                assert!(!f.adaptive_se_identified(), "{i} {bad}");
            }
        }
    }
    // the localization cuts: 1/(2 Φ⁻¹(0.9995)), half of it, and 1/Φ⁻¹(0.95),
    // by the normal's survival function, erfc(x/√2)/2
    let sf = |x: f64| 0.5 * libm::erfc(x / std::f64::consts::SQRT_2);
    assert!((sf(0.5 / fit::PARAM_SE_CUT) - 0.0005).abs() < 1e-15);
    assert_eq!(fit::ADAPTIVE_PARAM_SE_CUT, 0.5 * fit::PARAM_SE_CUT);
    assert!((sf(1.0 / fit::ADAPTIVE_FEEDBACK_REL_SE_CUT) - 0.05).abs() < 1e-15);
    // the cuts are χ² of 2 and 3 degrees of freedom at the j-th try's
    // share 0.001 / (j (j + 1)): the survival function there, 1 − P(χ² ≤
    // x), by the closed forms e^{−x/2} and erfc(√(x/2)) + √(2x/π) e^{−x/2}
    for j in [1u32, 2, 10, 1000] {
        let share = 1e-3 / (f64::from(j) * f64::from(j + 1));
        assert!(((-fit::lr_cut(2, j) / 2.0).exp() / share - 1.0).abs() < 1e-12);
        let x = fit::lr_cut(3, j);
        let sf3 = libm::erfc((x / 2.0).sqrt())
            + (2.0 * x / std::f64::consts::PI).sqrt() * (-x / 2.0).exp();
        assert!((sf3 / share - 1.0).abs() < 1e-10, "{j} {sf3}");
    }
}

/// The projected step's gain: 0 at an interior maximum and at a maximum on
/// a face of the set, where the unconstrained step leaves the set; the
/// quadratic's own gain `½ gᵀG⁻¹g` away from it.
#[test]
fn the_projected_gain_is_zero_at_an_optimum_inside_or_on_a_face() {
    let h = [2.0, 0.3, 0.3, 1.0];
    let c = [1.0, 1.0];
    // the quadratic −½ (θ − m)ᵀ H (θ − m): gradient H (m − θ)
    let grad = |th: [f64; 2], m: [f64; 2]| {
        let d = [m[0] - th[0], m[1] - th[1]];
        [h[0] * d[0] + h[1] * d[1], h[2] * d[0] + h[3] * d[1]]
    };
    let inside = [0.05, 0.9];
    assert!(fit::projected_gain(&inside, &grad(inside, inside), &h, &c) < 1e-15);
    // a maximum past a + b = cap: its nearest point in H's metric on the face
    let m = [0.3, 0.9];
    let face = region::project(&m, &h, &c, PERSISTENCE_CAP);
    assert!(fit::projected_gain(&face, &grad([face[0], face[1]], m), &h, &c) < 1e-12);
    // off the optimum, inside: ½ gᵀH⁻¹g
    let th = [0.05, 0.85];
    let g = grad(th, inside);
    let want = 0.5 * oracle::quad_form(&h, &g);
    assert!((fit::projected_gain(&th, &g, &h, &c) - want).abs() < 1e-15);
}

/// The state's bytes are the docs' formula, the call refuses past the cap
/// and takes the cap exactly.
#[test]
fn the_state_is_bounded_by_its_formula_and_the_cap() {
    for (asym, params, per) in [
        (false, None, (32, 96)),
        (true, None, (48, 144)),
        (false, Some(vec![0.05, 0.9]), (16, 64)),
        (true, Some(vec![0.03, 0.9, 0.03]), (24, 72)),
    ] {
        for k in [2, 3, 10] {
            let c = cfg(k, asym, params.clone());
            let k = k as u64;
            assert_eq!(c.stage_bytes(), per.0 * k * k + per.1, "{asym} {k}");
            let m = Dcc::new(c.clone()).unwrap();
            assert_eq!(m.bytes(), c.stage_bytes() + c.own_bytes());
            assert_eq!(
                c.peak_bytes(),
                c.stage_bytes() + c.own_bytes() + DCC_WARM_ROWS as u64 * 8 * (k + 2)
            );
        }
    }
    let mut c = cfg(3, true, None);
    let peak = c.peak_bytes();
    c.max_state_bytes = Some(peak);
    assert!(c.validate().is_ok());
    c.max_state_bytes = Some(peak - 1);
    assert!(c.validate().unwrap_err().contains("past max_state_bytes"));
    // the buffer is gone after the start
    let rows = adcc_stream(3, 1200, [0.04, 0.92, 0.04], 0.5, None, 8);
    let mut m = Dcc::new(cfg(3, true, None)).unwrap();
    for (t, z) in rows.iter().enumerate() {
        m.step(&[], &ys(z), 1.0, 1.0);
        let want = if !m.started() {
            (t as u64 + 1) * 8 * 5
        } else {
            0
        };
        assert_eq!(
            m.bytes(),
            m.cfg().stage_bytes() + m.cfg().own_bytes() + want,
            "{t}"
        );
    }
    assert!(m.started());
}

/// A save at every phase (in the start's buffer, at the start, after it)
/// loads and continues to the bit, with GARCH margins and without.
#[test]
fn a_save_and_load_continues_to_the_bit() {
    let rows = adcc_stream(2, 2900, [0.04, 0.92, 0.03], 0.4, None, 13);
    let mut with = cfg(2, true, None);
    with.margins = Some(GarchCfg {
        n_targets: 2,
        vol: GarchVol::Garch,
        dist: GarchDist::Normal,
        truncation: None,
        variance_targeting: false,
        warm_rows: 2000,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    });
    // a ring: a cap that holds 200 of the stage's rows, on a stream with no
    // correlation dynamics, so the start's buffer waits at its bound
    let mut ring = cfg(2, true, None);
    ring.max_state_bytes = Some(ring.stage_bytes() + ring.own_bytes() + 200 * ring.row_bytes());
    let flat: Vec<Vec<f64>> = {
        let mut s = 3;
        (0..1500)
            .map(|_| {
                let (x0, x1) = (normal(&mut s), normal(&mut s));
                vec![x0, 0.4 * x0 + 0.84f64.sqrt() * x1]
            })
            .collect()
    };
    for (c, rows) in [(cfg(2, true, None), &rows), (with, &rows), (ring, &flat)] {
        // cuts on either side of the row the start fires (review 584,
        // M4-11), read from `started()`, and through the stream
        let mut probe = Dcc::new(c.clone()).unwrap();
        let fires = rows
            .iter()
            .position(|z| {
                probe.step(&[], &ys(z), 1.0, 1.0);
                probe.started()
            })
            .map_or(rows.len() / 2, |t| t + 1);
        for cut in [100, fires - 1, fires, 1200, 1450] {
            if cut >= rows.len() {
                continue;
            }
            let mut a = Dcc::new(c.clone()).unwrap();
            let (head, tail) = rows.split_at(cut);
            run(&mut a, head);
            let bytes = rmp_serde::to_vec(&a.state()).unwrap();
            let s: State = rmp_serde::from_slice(&bytes).unwrap();
            let mut b = Dcc::restore(&s).unwrap();
            if c.max_state_bytes.is_some() && cut == 1450 {
                assert!(
                    a.stage.head != 0 && a.dropped() > 0,
                    "the cut is in the ring"
                );
            }
            let (x, y) = (run(&mut a, tail), run(&mut b, tail));
            for (p, q) in x.iter().zip(&y) {
                assert_eq!(
                    p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    q.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
            assert_eq!(
                rmp_serde::to_vec(&a.state()).unwrap(),
                rmp_serde::to_vec(&b.state()).unwrap()
            );
        }
    }
}

/// The margins are the `garch` model's: its variances and standardized
/// residuals to the bit, run beside it on the same returns.
#[test]
fn the_margins_are_the_garch_models() {
    let mut s = 31;
    let k = 2;
    let z = adcc_stream(k, 6000, [0.04, 0.92, 0.0], 0.5, None, 17);
    // GARCH(1,1) returns around the correlated innovations
    let mut v = [1.0; 2];
    let mut e: [f64; 2] = [0.0; 2];
    let ret: Vec<Vec<f64>> = z
        .iter()
        .map(|zt| {
            for i in 0..k {
                v[i] = 0.05 + 0.08 * e[i] * e[i] + 0.9 * v[i];
                e[i] = v[i].sqrt() * zt[i];
            }
            let _ = lcg(&mut s);
            e.to_vec()
        })
        .collect();
    let gcfg = GarchCfg {
        n_targets: k,
        vol: GarchVol::Garch,
        dist: GarchDist::Normal,
        truncation: None,
        variance_targeting: false,
        warm_rows: 1000,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    };
    let mut c = cfg(k, false, None);
    c.margins = Some(gcfg.clone());
    let mut m = Dcc::new(c).unwrap();
    let mut g = Garch::new(gcfg).unwrap();
    let mut rho_from = None;
    for (t, r) in ret.iter().enumerate() {
        let a = m.step(&[], &ys(r), 1.0, 1.0);
        let b = g.step(&[], &ys(r), 1.0, 1.0);
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits());
        assert_eq!(a.pred[1].to_bits(), b.pred[2].to_bits());
        if rho_from.is_none() && a.pred[2].is_finite() {
            rho_from = Some(t);
        }
    }
    // the correlation from the margins' start and the stage's, which may
    // have waited for twice its rows
    let from = rho_from.unwrap();
    let stage_rows = from - 1000;
    assert!(
        stage_rows >= DCC_WARM_ROWS
            && stage_rows % DCC_WARM_ROWS == 0
            && (stage_rows / DCC_WARM_ROWS).is_power_of_two(),
        "{from}"
    );
    assert!((m.coefficients()[1] - 0.92).abs() < 0.1);
}

/// A margin whose fitted ν is at most 4 is said once; one above it is
/// not.
#[test]
fn a_margin_with_no_fourth_moment_is_said_once() {
    let k = 2;
    let mut s = 5;
    let t3 = |s: &mut u64| {
        let chi: f64 = (0..3).map(|_| normal(s).powi(2)).sum();
        normal(s) / (chi / 3.0).sqrt() / 3f64.sqrt()
    };
    let mut gcfg = GarchCfg {
        n_targets: k,
        vol: GarchVol::Garch,
        dist: GarchDist::T,
        truncation: None,
        variance_targeting: false,
        warm_rows: 2000,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    };
    let mut c = cfg(k, false, None);
    c.margins = Some(gcfg.clone());
    let mut m = Dcc::new(c).unwrap();
    let mut said = 0;
    // t(3) innovations under GARCH(1,1) margins, a variance process to find
    let z: Vec<Vec<f64>> = (0..2300)
        .map(|_| (0..k).map(|_| t3(&mut s)).collect())
        .collect();
    for r in garch_returns(&z) {
        m.step(&[], &ys(&r), 1.0, 1.0);
        if let Some((_, nu)) = m.take_heavy_tail() {
            assert!(nu <= 4.0);
            said += 1;
        }
    }
    assert_eq!(said, 1);
    // t(10): not said
    gcfg.warm_rows = 2000;
    let mut c = cfg(k, false, None);
    c.margins = Some(gcfg);
    let mut m = Dcc::new(c).unwrap();
    let z: Vec<Vec<f64>> = (0..2300)
        .map(|_| {
            (0..k)
                .map(|_| {
                    let chi: f64 = (0..10).map(|_| normal(&mut s).powi(2)).sum();
                    normal(&mut s) / (chi / 10.0).sqrt() * (0.8f64).sqrt()
                })
                .collect()
        })
        .collect();
    for r in garch_returns(&z) {
        m.step(&[], &ys(&r), 1.0, 1.0);
        assert!(m.take_heavy_tail().is_none());
    }
}

/// A row of weight 0, or with a residual absent, steps nothing and leaves
/// no NaN: the next row reports as if it were not there, its clock step
/// decaying the weight alone.
#[test]
fn a_row_of_no_weight_or_a_missing_series_steps_nothing() {
    let rows = adcc_stream(2, 800, [0.04, 0.92, 0.03], 0.4, None, 6);
    let mut c = cfg(2, true, None);
    c.decay = Decay::Halflife(5000.0);
    let mut a = Dcc::new(c.clone()).unwrap();
    let mut b = Dcc::new(c).unwrap();
    for (t, z) in rows.iter().enumerate() {
        if t == 650 {
            b.step(&[], &ys(z), 0.0, 0.0);
            b.step(&[], &[Some(z[0]), None], 0.0, 1.0);
        }
        let (x, y) = (a.step(&[], &ys(z), 1.0, 1.0), b.step(&[], &ys(z), 1.0, 1.0));
        assert_eq!(
            x.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            y.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{t}"
        );
    }
    // A row with a series absent, two clock units on (review 584, M4-11):
    // it learns nothing but adds its weight to `weight_sum` and decays the
    // stage by its step, which the next learned row carries.
    // a stream whose recursion its rows identify by a few hundred rows
    let rows = adcc_stream(2, 2000, [0.06, 0.9, 0.04], 0.4, None, 6);
    let mut c = cfg(2, true, None);
    c.decay = Decay::Halflife(5000.0);
    let mut m = Dcc::new(c.clone()).unwrap();
    run(&mut m, &rows[..1700]);
    assert!(m.started(), "{} {}", m.start_lr(), m.refits());
    let (w0, stage_w) = (m.n_eff(), m.stage.w);
    let (f1, f2) = (c.decay.factor(1.0), c.decay.factor(2.0));
    let gap = m.step(&[], &[Some(rows[1700][0]), None], 2.0, 1.0);
    assert_eq!(gap.n_eff, w0);
    assert_eq!(m.n_eff(), f2 * w0 + 1.0);
    assert_eq!(m.stage.w, stage_w, "the stage learns nothing");
    let next = m.step(&[], &ys(&rows[1701]), 1.0, 1.0);
    assert_eq!(next.n_eff, f2 * w0 + 1.0);
    assert_eq!(
        m.stage.w,
        (f2 * f1) * stage_w + 1.0,
        "its step decays the stage"
    );
    // the weight a row of weight 0 leaves: decayed, not grown
    let mut m = Dcc::new(cfg(2, false, None)).unwrap();
    let first = m.step(&[], &ys(&rows[0]), 1.0, 0.0);
    assert_eq!(first.n_eff, 0.0);
    assert_eq!(m.n_eff(), 0.0);
    assert!(m.stage.qbar.iter().all(|v| *v == 0.0));
}

/// Under a decay the targets forget: a stream whose correlation turns
/// from 0.6 to -0.3 is read near -0.3 a few half-lives later, on
/// average over its last 1,000 rows,, and the gain
/// floors at `1 − λ`.
#[test]
fn a_decay_tracks_a_moving_correlation() {
    let mut s = 41;
    let k = 2;
    let mut c = cfg(k, false, Some(vec![0.03, 0.95]));
    c.decay = Decay::Halflife(200.0);
    let mut m = Dcc::new(c).unwrap();
    let mut last = 0.0;
    for t in 0..4000 {
        let rho: f64 = if t < 2000 { 0.6 } else { -0.3 };
        let (x, y) = (normal(&mut s), normal(&mut s));
        let z = [x, rho * x + (1.0 - rho * rho).sqrt() * y];
        if t >= 3000 {
            last += m.step(&[], &ys(&z), 1.0, 1.0).pred[0] / 1000.0;
        } else {
            m.step(&[], &ys(&z), 1.0, 1.0);
        }
    }
    // the mean correlation read over the last 1,000 rows
    assert!((last + 0.3).abs() < 0.1, "{last}");
    let (qbar, _) = m.targets();
    assert!((qbar[1] + 0.3).abs() < 0.2, "{qbar:?}");
    // the weight at its ceiling, 1 / (1 − λ)
    let lam = 0.5_f64.powf(1.0 / 200.0);
    assert!((m.stage.w - 1.0 / (1.0 - lam)).abs() < 2e-6 / (1.0 - lam));
}

/// A start over a span of the clock closes at its length, on the rows'
/// stamps, whatever rows it holds; its first span's buffer is checked
/// against the cap as rows come, warned of once past half and stopped at
/// the cap.
#[test]
fn a_start_on_the_clock_closes_at_its_span_and_holds_the_cap() {
    let rows = adcc_stream(2, 400, [0.04, 0.92, 0.0], 0.4, None, 2);
    // given parameters: the span alone decides where the start closes
    let mut c = cfg(2, false, Some(vec![0.05, 0.9]));
    c.warm_span = Some(99.5);
    let mut m = Dcc::new(c.clone()).unwrap();
    let mut opened = None;
    for (t, z) in rows.iter().enumerate() {
        m.stamp_next(Stamp::from(t as f64 * 0.5));
        let out = m.step(&[], &ys(z), 0.5, 1.0);
        if opened.is_none() && out.pred[0].is_finite() {
            opened = Some(t);
        }
    }
    // row 199 is the first at or past 99.5 after row 0
    assert_eq!(opened, Some(200));
    // the cap: past half warned once, past the cap stopped
    let fixed = c.stage_bytes() + c.own_bytes();
    c.max_state_bytes = Some(fixed + 100 * c.row_bytes());
    c.warm_span = Some(1e9);
    let mut m = Dcc::new(c).unwrap();
    let mut warned = 0;
    for (t, z) in rows.iter().enumerate() {
        m.stamp_next(Stamp::from(t as f64));
        m.step(&[], &ys(z), 1.0, 1.0);
        if m.take_state_warning().is_some() {
            warned += 1;
            // the first row whose bytes pass half the cap
            assert!(2 * m.bytes() > m.cfg().max_state_bytes.unwrap());
            assert!(2 * (m.bytes() - m.cfg().row_bytes()) <= m.cfg().max_state_bytes.unwrap());
        }
        if t < 100 {
            assert!(m.state_over_cap().is_none(), "{t}");
        }
    }
    assert_eq!(warned, 1);
    assert!(m.state_over_cap().is_some());
    assert_eq!(m.stage.rows(m.cfg()), 100);
}

/// Scaling every weight changes nothing but `weight_sum`.
#[test]
fn a_weights_scale_changes_only_the_weight() {
    let rows = adcc_stream(2, 900, [0.04, 0.92, 0.03], 0.4, None, 19);
    let mut a = Dcc::new(cfg(2, true, None)).unwrap();
    let mut b = Dcc::new(cfg(2, true, None)).unwrap();
    for z in &rows {
        let x = a.step(&[], &ys(z), 1.0, 1.0);
        let y = b.step(&[], &ys(z), 1.0, 4.0);
        for (p, q) in x.pred.iter().zip(&y.pred) {
            assert!((p - q).abs() <= 1e-12 * (1.0 + p.abs()) || (p.is_nan() && q.is_nan()));
        }
        assert_eq!(4.0 * x.n_eff, y.n_eff);
    }
}

/// A buffer whose target is not positive definite (two series the same)
/// identifies no correlation: it is withheld and keeps its rows, waiting
/// for twice them while the cap holds them, since clearing cannot cure a
/// shortage of rank; nothing is reported, no NaN is left in the state. The
/// given parameters wait on it too.
#[test]
fn a_degenerate_start_begins_again() {
    for params in [None, Some(vec![0.05, 0.9])] {
        let mut m = Dcc::new({
            let mut c = cfg(2, false, params);
            c.warm_rows = 50;
            c
        })
        .unwrap();
        for t in 0..400 {
            let v = if t % 2 == 0 { 1.0 } else { -1.0 };
            let out = m.step(&[], &[Some(v), Some(v)], 1.0, 1.0);
            assert!(out.pred[0].is_nan());
            if t >= 49 {
                assert!(m.no_effect() && !m.starting(), "{t}");
            }
        }
        // tried at 50, 100, 200 and 400 rows, the buffer kept
        assert_eq!((m.refits(), m.dropped()), (4, 0));
        assert_eq!(m.stage.rows(m.cfg()), 400);
        assert!(!m.started());
        assert!(m.stage.qbar.iter().all(|v| v.is_finite()));
    }
}

/// With GARCH margins, `predict_with` is the step without the step, to the
/// bit, on rows with a series absent and of weight 0 among them; `predict`
/// with no residuals the same but for the log-density.
#[test]
fn with_margins_predict_is_the_step() {
    let rows = garch_returns(&adcc_stream(2, 5000, [0.04, 0.92, 0.0], 0.5, None, 29));
    let mut c = cfg(2, false, None);
    c.warm_rows = 200;
    c.margins = Some(GarchCfg {
        n_targets: 2,
        vol: GarchVol::Gjr,
        dist: GarchDist::T,
        truncation: None,
        variance_targeting: false,
        warm_rows: 1000,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    });
    let mut m = Dcc::new(c).unwrap();
    let mut ready = 0;
    for (t, z) in rows.iter().enumerate() {
        let y: Vec<Option<f64>> = z
            .iter()
            .enumerate()
            .map(|(j, v)| (!(t % 13 == 5 && j == 1)).then_some(*v))
            .collect();
        let w = if t % 17 == 3 { 0.0 } else { 1.0 };
        let p = m.predict_with(&[], &y, 1.0);
        let q = m.predict(&[], 1.0);
        let s = m.step(&[], &y, 1.0, w);
        let bits = |r: &[f64]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&p.pred), bits(&s.pred), "{t}");
        let n = s.pred.len();
        assert_eq!(bits(&q.pred[..n - 1]), bits(&s.pred[..n - 1]), "{t}");
        assert_eq!(p.n_eff, s.n_eff);
        if s.pred.iter().all(|v| v.is_finite()) {
            ready += 1;
        }
    }
    assert!(ready > 300, "{ready}");
}

/// No count of tries ends a start's wait (review W13, A2): the buffer is
/// bounded by `max_state_bytes` alone. On a null stream under a cap that
/// holds 700 rows the buffer grows to the cap and stays there, the oldest
/// row leaving as each new one comes, each try on rows the last did not
/// see; it is never cleared, never past the cap and never refused, and the
/// wait is named on every row after the first try. A stream that its first
/// few hundred rows do not identify, at `warm_rows = 100`, is identified
/// once its buffer holds enough rows, past four times `warm_rows`, where a
/// cap of two refits once cleared it at 400 rows and began again.
#[test]
fn a_start_waits_on_its_evidence_bounded_by_the_cap_alone() {
    let mut c = cfg(3, false, None);
    c.warm_rows = 100;
    c.max_state_bytes = Some(c.stage_bytes() + c.own_bytes() + 700 * c.row_bytes());
    let null = adcc_stream(3, 6000, [0.0, 0.0, 0.0], 0.5, None, 4);
    let mut m = Dcc::new(c.clone()).unwrap();
    let mut most = 0;
    for (t, z) in null.iter().enumerate() {
        let out = m.step(&[], &ys(z), 1.0, 1.0);
        assert!(out.pred[0].is_nan());
        let rows = m.stage.rows(m.cfg());
        assert!(rows >= most.min(700), "{t}: the buffer shrank to {rows}");
        most = most.max(rows);
        assert!(m.bytes() <= c.max_state_bytes.unwrap(), "{t}");
        assert!(m.state_over_cap().is_none(), "{t}");
        if t >= 99 {
            assert!(m.no_effect() && !m.starting(), "{t}");
        }
    }
    assert_eq!(most, 700);
    // 100, 200, 400, then 700 held at 800, 1,600 and 3,200 rows seen: a
    // try at each doubling (review 584, M4-5)
    assert_eq!(m.refits(), 6);
    assert_eq!(m.dropped(), 6000 - 700);
    // the ring replays in order: the start's targets are the latest 700
    // rows' means, in the order they came
    let (mut ring, mut want) = (m.clone(), m.clone());
    ring.start();
    want.stage.buffer.rotate_left(want.stage.head * 5);
    want.stage.head = 0;
    want.start();
    assert_eq!(ring.stage.qbar, want.stage.qbar);
    assert_eq!(ring.stage.lr.to_bits(), want.stage.lr.to_bits());
    let mut later = 0;
    for seed in [5u64, 6, 7, 8, 9, 10] {
        let rows = adcc_stream(3, 6000, [0.03, 0.95, 0.0], 0.5, None, seed);
        let mut m = Dcc::new(c.clone()).unwrap();
        let out = run(&mut m, &rows);
        let first = out.iter().position(|p| p[0].is_finite());
        assert!(m.started() && m.start_sound(), "{seed}: {first:?}");
        later += usize::from(first.unwrap() > 400);
    }
    assert!(later > 0, "every seed started within 400 rows");
}

/// A try that is identified but short of its optimum is not withheld: the
/// wait after it is the start's own warm-up, not `not_identified`, whatever
/// the try before it found (review W13, A3).
#[test]
fn a_wait_names_its_last_try_alone() {
    let mut m = Dcc::new(cfg(3, false, None)).unwrap();
    m.wait(true);
    assert!(m.no_effect() && !m.starting());
    m.wait(false);
    assert!(!m.no_effect() && m.starting());
    assert_eq!(m.refits(), 2);
}

/// The estimator under a decay (review W13, A3): a start fitted on rows
/// whose weights decay, the weight the decayed sum of the rows' (so the
/// gain tends to its floor `1 − λ`), the information a decayed mean, and
/// the estimate
/// near the truth over a half-life long against the recursion's memory,
/// in the set throughout, DCC and ADCC alike.
#[test]
fn the_estimate_under_a_decay_finds_the_truth() {
    for (asym, seed) in [(false, 61u64), (true, 62)] {
        let k = 3;
        let truth = [0.04, 0.92, if asym { 0.04 } else { 0.0 }];
        let rows = adcc_stream(k, 30000, truth, 0.5, None, seed);
        let mut c = cfg(k, asym, None);
        c.decay = Decay::Halflife(5000.0);
        let mut m = Dcc::new(c).unwrap();
        let mut path = Vec::new();
        for (t, z) in rows.iter().enumerate() {
            m.step(&[], &ys(z), 1.0, 1.0);
            if m.started() {
                assert!(m.persistence() <= PERSISTENCE_CAP + 1e-15);
                assert!(m.coefficients().iter().all(|v| *v >= 0.0));
                if t >= 20000 {
                    path.push(m.coefficients());
                }
            }
        }
        assert!(m.started() && m.start_sound());
        let lam = 0.5_f64.powf(1.0 / 5000.0);
        // the weight of 30,000 unit rows by its closed form, which tends to
        // the ceiling 1/(1 − λ) and floors the gain at 1 − λ
        let want = (1.0 - lam.powi(30000)) / (1.0 - lam);
        assert!(
            (m.stage.w - want).abs() < 1e-9 * want,
            "{} {want}",
            m.stage.w
        );
        // the estimate's mean over the last 10,000 rows
        let mean: Vec<f64> = (0..m.cfg().n_params())
            .map(|i| path.iter().map(|p| p[i]).sum::<f64>() / path.len() as f64)
            .collect();
        assert!((mean[0] - truth[0]).abs() < 0.015, "{asym} {mean:?}");
        assert!((mean[1] - truth[1]).abs() < 0.04, "{asym} {mean:?}");
        if asym {
            assert!((mean[2] - truth[2]).abs() < 0.03, "{mean:?}");
        }
        // the information is a decayed mean of the rows', positive definite
        let p = m.cfg().n_params();
        let mut l = vec![0.0; p * p];
        assert!(mat::cholesky(&m.stage.h, p, &mut l));
        assert_eq!(m.repairs(), 0);
    }
}

/// A3: the default first try is at `max(64, next_power_of_two(2 * k))`
/// rows, fitting waits until `n_kish > k` (even when raw row count exceeds
/// `k`), and short or noisy starts withhold under the sandwich gate before
/// doubling to a well-localized start.
#[test]
fn default_start_and_kish_and_se_gate_hold() {
    assert_eq!(default_dcc_warm_rows(2, false), 64);
    assert_eq!(default_dcc_warm_rows(32, true), 64);
    assert_eq!(default_dcc_warm_rows(33, false), 128);
    assert_eq!(default_dcc_warm_rows(65, true), 256);

    // Concentrated weights: 64 rows have n_kish ≈ 1.0001 <= k = 3, so fitting
    // withholds as not_identified even though Q̄ is numerically positive definite.
    let rows = adcc_stream(3, 128, [0.05, 0.90, 0.0], 0.5, None, 71);
    let mut c = cfg(3, false, None);
    c.warm_rows = 64;
    let mut m = Dcc::new(c).unwrap();
    for (t, z) in rows[..64].iter().enumerate() {
        let w = if t == 0 { 1e6 } else { 1.0 };
        let out = m.step(&[], &ys(z), 1.0, w);
        assert!(out.pred[0].is_nan());
    }
    assert!(!m.started() && m.no_effect(), "n_kish <= k must withhold");

    // Adaptive doubling from default_dcc_warm_rows starts cleanly before 500
    // on a well-identified stream, while an explicit warm_rows override stands.
    let long = adcc_stream(3, 1200, [0.05, 0.90, 0.04], 0.5, None, 73);
    for asym in [false, true] {
        let mut c = cfg(3, asym, None);
        c.warm_rows = default_dcc_warm_rows(3, asym);
        let mut m = Dcc::new(c).unwrap();
        let out = run(&mut m, &long);
        let first = out.iter().position(|p| p[0].is_finite()).unwrap();
        assert!(
            (64..=512).contains(&first) && first % 64 == 0 && (first / 64).is_power_of_two(),
            "asym={asym} started at {first}"
        );
        assert!(m.start_sound() && !m.no_effect());
    }

    // The default start's sandwich gate round-trips and starts cleanly on
    // heavy-tailed t(5) streams, with power-of-two weight invariance.
    let t5_rows = adcc_stream(3, 2200, [0.05, 0.90, 0.0], 0.5, Some(5.0), 79);
    let mut c_adapt = cfg(3, false, None);
    c_adapt.warm_rows = default_dcc_warm_rows(3, false);
    c_adapt.adaptive_start = true;
    let mut m_a = Dcc::new(c_adapt.clone()).unwrap();
    let rt: State = rmp_serde::from_slice(&rmp_serde::to_vec(&m_a.state()).unwrap()).unwrap();
    assert!(Dcc::restore(&rt).unwrap().cfg().adaptive_start);
    let mut m_b = Dcc::new(c_adapt).unwrap();
    let mut first_t5 = None;
    for (t, z) in t5_rows.iter().enumerate() {
        let pa = m_a.step(&[], &ys(z), 1.0, 1.0);
        let _pb = m_b.step(&[], &ys(z), 1.0, 4.0);
        assert_eq!(m_a.started(), m_b.started(), "t={t}");
        if pa.pred[0].is_finite() && first_t5.is_none() {
            first_t5 = Some(t);
        }
    }
    let ft = first_t5.expect("a t(5) stream should start within 2200 rows");
    assert!(
        (256..=2048).contains(&ft) && ft % 64 == 0 && (ft / 64).is_power_of_two(),
        "t(5) started at {ft}"
    );
}

/// Atomic cap checks in `Dcc::step_into`:
/// - Margin `g_total == g.cfg().cap()` is admitted (`>` not `>=`), while
///   `g_total > g.cfg().cap()` records exact `g_total + stage_bytes + 32 + 8 * stage.buffer.len()`.
/// - `learns && !started && warm_span.is_some() && tried == 0` refuses breach on zero-weight rows.
/// - `margins: None` checks `y.len() >= k && y[..k].iter().all(finite)` (not `||`).
/// - `margins: Some(g)` checks `m.pred[2 * j + 1]` (std resid), not `m.pred[2 * j]` (variance).
#[test]
fn step_into_cap_checks_margins_zero_weight_and_missing_targets() {
    // 1. Margins with `warm_span`: exact cap boundary `g_total == g.cfg().cap()` admitted;
    //    `g_total > g.cfg().cap()` records exact `with = g_total + stage_bytes + 32 + 8 * buf_len`.
    let g_base = GarchCfg {
        n_targets: 2,
        vol: GarchVol::Garch,
        dist: GarchDist::Normal,
        truncation: None,
        variance_targeting: false,
        warm_rows: 1000,
        warm_span: Some(100.0),
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    };
    let mut c = cfg(2, false, None);
    c.margins = Some(g_base);
    c.warm_span = Some(100.0);
    // Size cap so margins' own cap (`dcc.cap() - stage_bytes - own_bytes`) fits exactly 3 buffered rows per target.
    let probe = Dcc::new(c.clone()).unwrap();
    let m_cap_3 = Garch::state_bytes(probe.margins.as_ref().unwrap().cfg(), 3);
    let dcc_cap = m_cap_3 + c.stage_bytes() + c.own_bytes();
    c.max_state_bytes = Some(dcc_cap);
    let mut m = Dcc::new(c).unwrap();
    assert_eq!(m.margins.as_ref().unwrap().cfg().cap(), m_cap_3);

    // Rows 1..=3: row 3 hits `g_total == g.cfg().cap()` exactly -> MUST be admitted (`>` not `>=`)!
    for i in 0..3 {
        m.stamp_next(Stamp::Raw(i as f64, 0.0));
        m.step(&[], &[Some(0.1 * (i + 1) as f64), Some(-0.2)], 1.0, 1.0);
        assert_eq!(
            m.state_over_cap(),
            None,
            "row {i} at/below margin cap must be admitted"
        );
    }

    // Populate `stage.buffer` with 2 elements to pin `g_total + stage_bytes + 32 + 8 * len`
    // against every arithmetic mutant (`+ -> *`, `+ -> -`, `* -> +`).
    let mut m_breach = m.clone();
    m_breach.stage.buffer = vec![0.5, -0.5];
    let g_total = m_breach
        .margins
        .as_ref()
        .unwrap()
        .span_cap_check(&[], &[Some(0.5), Some(-0.5)], 1.0, 1.0)
        .unwrap();
    assert!(g_total > m_breach.margins.as_ref().unwrap().cfg().cap());
    let expected_with = g_total
        + m_breach.cfg.stage_bytes()
        + m_breach.cfg.own_bytes()
        + 8 * m_breach.stage.buffer.len() as u64;
    m_breach.stamp_next(Stamp::Raw(3.0, 0.0));
    m_breach.step(&[], &[Some(0.5), Some(-0.5)], 1.0, 1.0);
    assert_eq!(m_breach.state_over_cap(), Some((expected_with, dcc_cap)));

    // 2. `margins: None`, `warm_span: Some(100.0)`: cap fits exactly 3 rows in `stage`.
    let mut c_none = cfg(2, false, None);
    c_none.warm_span = Some(100.0);
    let cap_none = c_none.stage_bytes() + c_none.own_bytes() + 3 * c_none.row_bytes();
    c_none.max_state_bytes = Some(cap_none);
    let mut m_none = Dcc::new(c_none).unwrap();
    for i in 0..3 {
        m_none.stamp_next(Stamp::Raw(i as f64, 0.0));
        m_none.step(&[], &[Some(0.2), Some(-0.3)], 1.0, 1.0);
        assert_eq!(m_none.state_over_cap(), None);
    }
    assert!(m_none.bytes() + m_none.cfg.row_bytes() > cap_none);

    // (a) Zero-weight row at cap (`learns = false`, `tried = 0`): must NOT breach (`&&`, not `||`).
    let mut m_zero = m_none.clone();
    m_zero.stamp_next(Stamp::Raw(3.0, 0.0));
    m_zero.step(&[], &[Some(0.2), Some(-0.3)], 1.0, 0.0);
    assert_eq!(m_zero.state_over_cap(), None);

    // (b) Missing target (`y.len() >= k` true, `all(finite)` false): must NOT breach (`&&`, not `||`).
    let mut m_miss = m_none.clone();
    m_miss.stamp_next(Stamp::Raw(3.0, 0.0));
    m_miss.step(&[], &[Some(0.2), None], 1.0, 1.0);
    assert_eq!(m_miss.state_over_cap(), None);

    // 3. `margins: Some(g)` where margins HAVE started (emitting finite variance at `pred[2*j]`),
    //    `dcc` at its cap (`with > cap`), missing targets (`pred[2*j + 1]` is NaN):
    //    must NOT breach (`2 * j + 1`, not `2 * j * 1`)!
    let rows_ms = garch_returns(&adcc_stream(2, 4000, [0.04, 0.92, 0.0], 0.5, None, 31));
    let mut c_ms = cfg(2, false, None);
    c_ms.margins = Some(GarchCfg {
        n_targets: 2,
        vol: GarchVol::Garch,
        dist: GarchDist::Normal,
        truncation: None,
        variance_targeting: false,
        warm_rows: 100,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    });
    c_ms.warm_span = Some(10_000.0);
    let mut m_ms = Dcc::new(c_ms).unwrap();
    let mut t_step = 0usize;
    for z in &rows_ms {
        m_ms.stamp_next(Stamp::Raw(t_step as f64, 0.0));
        m_ms.step(&[], &[Some(z[0]), Some(z[1])], 1.0, 1.0);
        t_step += 1;
        // the margins started: a buffer of rows read by a null margin
        // starts afresh when it does
        if m_ms.stage.rows(m_ms.cfg()) >= 2 && m_ms.margins().unwrap().started() == [true, true] {
            break;
        }
    }
    assert!(
        m_ms.stage.rows(m_ms.cfg()) >= 2 && !m_ms.started(),
        "margins must have started while DCC is still in its warm_span"
    );
    // Pin cap to current `bytes()` so any usable positive-weight row would exceed cap (`with > cap`).
    let cap_ms = m_ms.bytes();
    m_ms.cfg.max_state_bytes = Some(cap_ms);
    assert!(m_ms.bytes() + m_ms.cfg.row_bytes() > cap_ms);
    // Missing targets: `g.predict_with(&[], &[None, None], 0.0)` has finite variance at `2*j`
    // and NaN std_resid at `2*j + 1`, so `usable` must be `false` -> no breach!
    let p_none = m_ms
        .margins
        .as_ref()
        .unwrap()
        .predict_with(&[], &[None, None], 0.0);
    assert!(p_none.pred[0].is_finite() && p_none.pred[2].is_finite());
    assert!(p_none.pred[1].is_nan() && p_none.pred[3].is_nan());
    m_ms.stamp_next(Stamp::Raw(t_step as f64, 0.0));
    m_ms.step(&[], &[None, None], 1.0, 1.0);
    assert_eq!(m_ms.state_over_cap(), None);
}

/// GARCH(1,1) margins at the default start for `k` series.
fn default_margins(k: usize) -> GarchCfg {
    GarchCfg {
        n_targets: k,
        vol: GarchVol::Garch,
        dist: GarchDist::Normal,
        truncation: None,
        variance_targeting: false,
        warm_rows: 64,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: true,
        decay: crate::Decay::Halflife(f64::INFINITY),
    }
}

/// M4-7 (review 584): a series with no variance process (its margin's start
/// never rejects a constant variance) standardizes by that constant, the
/// mean of its squared returns before the row, so the correlation stage
/// runs and every pair reports. Its own variance stays null. Before, one
/// such margin silenced every pair for good.
#[test]
fn a_margin_with_no_variance_process_standardizes_by_its_constant() {
    let k = 2;
    let z = adcc_stream(k, 6000, [0.04, 0.93, 0.0], 0.5, None, 23);
    // series 0 a GARCH(1,1), series 1 homoskedastic at variance 4
    let mut v = 1.0;
    let mut e0 = 0.0_f64;
    let rows: Vec<Vec<f64>> = z
        .iter()
        .map(|zt| {
            v = 0.05 + 0.1 * e0 * e0 + 0.85 * v;
            e0 = v.sqrt() * zt[0];
            vec![e0, 2.0 * zt[1]]
        })
        .collect();
    let mut c = cfg(k, false, None);
    c.margins = Some(default_margins(k));
    c.warm_rows = default_dcc_warm_rows(k, false);
    // a cap whose margins' buffers reach their bound at about 2,000 rows,
    // where a try holds all the evidence it can: at 1,000 the GARCH margin's
    // tries, at each doubling of the rows and at the level spent over them,
    // did not tell it from a constant variance by 6,000 rows
    c.max_state_bytes = Some(96_000);
    let mut m = Dcc::new(c).unwrap();
    let mut first = None;
    for (t, r) in rows.iter().enumerate() {
        let out = m.step(&[], &ys(r), 1.0, 1.0);
        if first.is_none() && out.pred[2].is_finite() {
            first = Some(t);
            assert!(
                out.pred[1].is_nan(),
                "the null margin's variance stays null"
            );
            assert!(out.pred[0].is_finite());
            // its residual is the return over the root of the mean square
            // of the returns before it
            let ms = rows[..t].iter().map(|r| r[1] * r[1]).sum::<f64>() / t as f64;
            assert!(
                (m.null_e2[1] - (ms * t as f64 + r[1] * r[1]) / (t + 1) as f64).abs() < 1e-9 * ms
            );
        }
    }
    let margins = m.margins().unwrap();
    assert_eq!(margins.started(), vec![true, false]);
    assert!(margins.no_effect_at_bound(1));
    let t = first.expect("the pair reports");
    assert!(m.started() && t < 6000);
    assert!(
        (m.coefficients()[0] - 0.04).abs() < 0.03,
        "{:?}",
        m.coefficients()
    );
    // the state goes on to the bit after a save
    let mut back = Dcc::restore(&m.state()).unwrap();
    for r in &rows[..50] {
        let (a, b) = (
            m.step(&[], &ys(r), 1.0, 1.0),
            back.step(&[], &ys(r), 1.0, 1.0),
        );
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.pred), bits(&b.pred));
    }
}

/// X1's condition on M4-7: when a margin the stage has read by its null
/// finds its own process, the stage starts afresh from that row, so no fit
/// reads a series standardized two ways: a stage still buffering drops its
/// buffer, and one already started starts again (its tries counted on).
#[test]
fn a_stage_read_by_a_null_starts_afresh_when_that_margin_starts() {
    let k = 2;
    // series 1 homoskedastic for 2,500 rows, then a strong GARCH; series 0
    // homoskedastic throughout, the correlation constant, so the stage
    // buffers on both nulls until series 1's margin finds its process
    let mut s = 61;
    let (mut v, mut e1) = (1.0, 0.0_f64);
    let rows: Vec<Vec<f64>> = (0..9000)
        .map(|t| {
            let (x0, x1) = (normal(&mut s), normal(&mut s));
            let z1 = 0.5 * x0 + 0.75f64.sqrt() * x1;
            if t >= 2500 {
                v = 0.05 + 0.15 * e1 * e1 + 0.8 * v;
                e1 = v.sqrt() * z1;
            } else {
                e1 = z1;
            }
            vec![x0, e1]
        })
        .collect();
    let mut c = cfg(k, false, None);
    c.margins = Some(default_margins(k));
    // the margins' buffers reach their bound at about 1,500 rows
    c.max_state_bytes = Some(48_000);
    let mut m = Dcc::new(c.clone()).unwrap();
    let mut restarted = false;
    for r in &rows {
        let (before, was_nulled) = (m.stage.rows(&m.cfg), m.nulled[1]);
        m.step(&[], &ys(r), 1.0, 1.0);
        let after = m.stage.rows(&m.cfg);
        if m.margins().unwrap().started()[1] {
            // the row the margin started on, read and learned by the null
            // as it was predicted; the stage starts afresh at its end
            assert!(was_nulled && !m.nulled[1], "{was_nulled}");
            assert!(!m.started() && before > 1 && after == 0, "{before} {after}");
            restarted = true;
            break;
        }
    }
    assert!(
        restarted,
        "the margin found its process after the stage read its null"
    );
    // a stage already started on a series read by its null starts again
    // too: its start is a fit of rows standardized one way. A state saved
    // with the series still marked after its margin started starts afresh
    // on its first learned row, before the row is learned.
    let mut m = Dcc::new(c).unwrap();
    m.stage.started = true;
    m.stage.refits = 3;
    m.nulled = vec![false, true];
    let mut report = Step {
        pred: vec![1.0, 0.5, 1.0, 0.5],
        ..Default::default()
    };
    m.hold_one_way(k, &report);
    assert!(!m.started() && m.refits() == 3 && m.nulled == [false, false]);
    // a row whose series 1 has no residual of its margin marks it
    report.pred[3] = f64::NAN;
    m.hold_one_way(k, &report);
    assert_eq!(m.nulled, [false, true]);
}

/// Hard rule 2 through a margin's transitions (THY-04, review 2026-12-05):
/// on the row a margin first reaches its bound with no variance process,
/// and on the row it later finds its process, `step` reads each series'
/// constant-variance null as `predict_with` does, from the margins as the
/// row found them, so the two agree to the bit on every row. The stage,
/// started on the series read by its null, starts afresh at the end of the
/// row the margin starts on, so the next row is read from the fresh stage
/// by both. Before, `step` read the null after the margins learned the row:
/// on those two rows its residual, and so its log-density, was another
/// number than the prediction's, and the next row was read from the stage
/// fitted on the other standardization.
#[test]
fn predict_with_is_the_step_through_a_margins_bound_and_its_start() {
    let k = 2;
    // series 0 a GARCH(1,1) throughout; series 1 homoskedastic for 3,000
    // rows, long enough for its margin to reach its bound on its null and
    // the stage to start on it, then a strong GARCH its margin finds; the
    // correlation a DCC(1,1)
    let z = adcc_stream(k, 9000, [0.04, 0.93, 0.0], 0.5, None, 71);
    let (mut v0, mut e0, mut v1, mut e1) = (1.0, 0.0_f64, 1.0, 0.0_f64);
    let rows: Vec<Vec<f64>> = z
        .iter()
        .enumerate()
        .map(|(t, zt)| {
            v0 = 0.05 + 0.1 * e0 * e0 + 0.85 * v0;
            e0 = v0.sqrt() * zt[0];
            if t >= 3000 {
                v1 = 0.05 + 0.15 * e1 * e1 + 0.8 * v1;
                e1 = v1.sqrt() * zt[1];
            } else {
                e1 = zt[1];
            }
            vec![e0, e1]
        })
        .collect();
    let mut c = cfg(k, false, None);
    c.margins = Some(default_margins(k));
    c.warm_rows = default_dcc_warm_rows(k, false);
    c.max_state_bytes = Some(48_000);
    let mut m = Dcc::new(c).unwrap();
    let bits = |r: &[f64]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let (mut at_bound, mut found) = (None, None);
    let mut started_on_null = false;
    for (t, r) in rows.iter().enumerate() {
        let y = ys(r);
        let p = m.predict_with(&[], &y, 1.0);
        let bound_before = m.margins().unwrap().no_effect_at_bound(1);
        let s = m.step(&[], &y, 1.0, 1.0);
        assert_eq!(bits(&p.pred), bits(&s.pred), "row {t}");
        assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits(), "row {t}");
        let g = m.margins().unwrap();
        if !bound_before && g.no_effect_at_bound(1) && at_bound.is_none() {
            at_bound = Some(t);
        }
        if g.started()[1] && found.is_none() {
            found = Some(t);
            // the stage that read series 1 by its null starts afresh at
            // the end of this row: the next row reads no correlation
            assert!(!m.started() && m.stage.rows(&m.cfg) == 0, "row {t}");
            assert_eq!(m.nulled, [false, false]);
        }
        if found.is_none() && m.started() && m.nulled[1] {
            started_on_null = true;
        }
    }
    let (b, f) = (at_bound.expect("bound"), found.expect("start"));
    assert!(b < f && started_on_null, "{b} {f} {started_on_null}");
    assert!(m.started(), "the fresh stage starts again");
}

/// The bytes the model's state holds now, as its own accountant counts them
/// ([`OnlineModel::grown_bytes`]): the whole of it, not none, and not a byte.
#[test]
fn grown_bytes_is_the_margins_stage_and_buffer() {
    use crate::OnlineModel;
    let mut m = Dcc::new(cfg(2, false, None)).unwrap();
    let fresh = m.grown_bytes().unwrap();
    assert!(fresh > 1);
    assert_eq!(fresh, m.bytes());
    let rows: Vec<Vec<f64>> = (0..30)
        .map(|i| vec![(i as f64).sin(), (i as f64).cos()])
        .collect();
    run(&mut m, &rows);
    assert_eq!(m.grown_bytes(), Some(m.bytes()));
    assert!(m.bytes() > fresh, "the buffer holds the rows");
}

/// A stage's values are ones a stream writes only if each of them is: any
/// one of them off (a weight below 0 or not finite, a carried decay outside
/// `[0, 1]`, a parameter below 0, infinite, or not a number once started, a
/// vector with a value that is not finite) is a state refused, whichever
/// others hold.
#[test]
fn a_stage_with_any_value_off_has_not_the_values_a_stream_writes() {
    let mut good = Dcc::new(cfg(2, true, None)).unwrap().stage.clone();
    good.started = true;
    good.theta = vec![0.1, 0.8];
    good.w = 3.0;
    good.pending = 0.5;
    for v in [
        &mut good.qbar,
        &mut good.nbar,
        &mut good.q,
        &mut good.dq,
        &mut good.h,
        &mut good.buffer,
    ] {
        v.clear();
        v.extend([0.5, -0.25]);
    }
    assert!(good.has_values());
    let mut not_started = good.clone();
    not_started.started = false;
    not_started.theta = vec![f64::NAN, f64::NAN];
    assert!(
        not_started.has_values(),
        "a start's parameters are not numbers yet"
    );
    let mut zero = good.clone();
    (zero.w, zero.pending, zero.theta) = (0.0, 0.0, vec![0.0, 1.0]);
    assert!(zero.has_values(), "the edges are values");
    let mut one = good.clone();
    one.pending = 1.0;
    assert!(one.has_values());
    type Corrupt = Box<dyn Fn(&mut Stage)>;
    let bad: Vec<(&str, Corrupt)> = vec![
        ("w infinite", Box::new(|s| s.w = f64::INFINITY)),
        ("w NaN", Box::new(|s| s.w = f64::NAN)),
        ("w negative", Box::new(|s| s.w = -1.0)),
        ("pending above 1", Box::new(|s| s.pending = 1.5)),
        ("pending below 0", Box::new(|s| s.pending = -0.5)),
        ("pending NaN", Box::new(|s| s.pending = f64::NAN)),
        (
            "theta NaN once started",
            Box::new(|s| s.theta[1] = f64::NAN),
        ),
        ("theta negative", Box::new(|s| s.theta[0] = -0.1)),
        ("theta infinite", Box::new(|s| s.theta[0] = f64::INFINITY)),
        ("qbar", Box::new(|s| s.qbar[1] = f64::NAN)),
        ("nbar", Box::new(|s| s.nbar[0] = f64::INFINITY)),
        ("q", Box::new(|s| s.q[1] = f64::NAN)),
        ("dq", Box::new(|s| s.dq[0] = f64::NEG_INFINITY)),
        ("h", Box::new(|s| s.h[1] = f64::NAN)),
        ("buffer", Box::new(|s| s.buffer[0] = f64::INFINITY)),
    ];
    for (what, corrupt) in &bad {
        let mut s = good.clone();
        corrupt(&mut s);
        assert!(!s.has_values(), "{what}");
    }
    // A parameter negative before the start is no better.
    let mut s = not_started.clone();
    s.theta[0] = -1.0;
    assert!(!s.has_values());
}

/// Skipping `null_residuals` when no margin waits at its bound stays
/// bit-identical across unstarted warm-up, steady state, missing/NaN targets
/// right after finite rows (no stale thread-local `ROW` scratch leak), zero
/// weight, restored `nulled` flags with started margins, and `margins = None`.
#[test]
fn null_residuals_fast_path_edge_cases_match_predict_and_do_not_leak_scratch() {
    let k = 2;
    let bits = |r: &[f64]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();

    // 1. With margins: unstarted -> steady state -> None -> NaN -> zero weight -> finite.
    let rows = garch_returns(&adcc_stream(k, 5000, [0.04, 0.92, 0.0], 0.5, None, 29));
    let mut c = cfg(k, false, None);
    c.warm_rows = 200;
    c.margins = Some(GarchCfg {
        n_targets: k,
        vol: GarchVol::Gjr,
        dist: GarchDist::T,
        truncation: None,
        variance_targeting: false,
        warm_rows: 1000,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    });
    let mut m = Dcc::new(c).unwrap();
    for (t, r) in rows.iter().enumerate() {
        let y = ys(r);
        let p = m.predict_with(&[], &y, 1.0);
        let s = m.step(&[], &y, 1.0, 1.0);
        assert_eq!(bits(&p.pred), bits(&s.pred), "warm/steady row {t}");
        assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits(), "warm/steady row {t}");
    }
    assert!(m.started() && m.margins().unwrap().started().iter().all(|&s| s));
    assert!(!m.margins().unwrap().any_no_effect_at_bound());

    // Immediately after finite rows (so thread-local `ROW.zs` holds finite
    // values), feed missing target, NaN target, zero-weight, and normal rows.
    let w_before = m.stage.w;
    let missing = [None, Some(0.5)];
    let p_miss = m.predict_with(&[], &missing, 1.0);
    let s_miss = m.step(&[], &missing, 1.0, 1.0);
    assert_eq!(bits(&p_miss.pred), bits(&s_miss.pred));
    assert!(
        s_miss.pred.last().unwrap().is_nan(),
        "log-density must stay NaN when a target is missing"
    );
    assert_eq!(
        m.stage.w.to_bits(),
        w_before.to_bits(),
        "stage must not learn a row with a missing target"
    );

    let nan_y = [Some(f64::NAN), Some(0.25)];
    let p_nan = m.predict_with(&[], &nan_y, 1.0);
    let s_nan = m.step(&[], &nan_y, 1.0, 1.0);
    assert_eq!(bits(&p_nan.pred), bits(&s_nan.pred));
    assert_eq!(m.stage.w.to_bits(), w_before.to_bits());

    let finite = [Some(0.3), Some(-0.4)];
    let p_zero = m.predict_with(&[], &finite, 1.0);
    let s_zero = m.step(&[], &finite, 1.0, 0.0);
    assert_eq!(bits(&p_zero.pred), bits(&s_zero.pred));
    assert_eq!(m.stage.w.to_bits(), w_before.to_bits());

    let p_fin = m.predict_with(&[], &finite, 1.0);
    let s_fin = m.step(&[], &finite, 1.0, 1.0);
    assert_eq!(bits(&p_fin.pred), bits(&s_fin.pred));
    assert!(m.stage.w > w_before);

    // 2. Loaded state edge case: `nulled[0] == true` while all margins are
    // already started (`!any_no_effect_at_bound()`). `hold_one_way` must still
    // start the stage afresh on the next learned usable row and clear `nulled`.
    let mut restored = m.clone();
    restored.nulled[0] = true;
    assert!(!restored.margins().unwrap().any_no_effect_at_bound());
    let _ = restored.step(&[], &finite, 1.0, 1.0);
    assert!(
        !restored.started(),
        "stage must start afresh on nulled->own"
    );
    assert_eq!(restored.nulled, [false, false]);
    assert_eq!(restored.stage.rows(&restored.cfg), 1);

    // 3. `margins = None` with finite and missing targets.
    let mut bare = Dcc::new(cfg(k, false, None)).unwrap();
    for y in [
        [Some(0.2), Some(-0.3)],
        [None, Some(0.4)],
        [Some(0.5), Some(0.1)],
    ] {
        let p = bare.predict_with(&[], &y, 1.0);
        let s = bare.step(&[], &y, 1.0, 1.0);
        assert_eq!(bits(&p.pred), bits(&s.pred));
    }
}
