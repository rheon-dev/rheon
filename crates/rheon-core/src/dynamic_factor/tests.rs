//! Unit tests of [`super::DynamicFactor`]: the collapsed filter against the
//! textbook filter on the full `n x n` innovation covariance (faer's LU), the
//! fixed-lag smoother against the whole-prefix Rauch-Tung-Striebel smoother,
//! the start on data with factors and without, rule 9, breaks and the state.

use super::*;
use crate::oracle;

mod gaps;
mod level;
mod streams;
mod trial;

/// A seeded standard normal stream (Philox words through `ppnd16`).
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> f64 {
        self.0 += 1;
        crate::philox::normal(crate::philox::philox4x64([self.0, 0, 0, 0], [811, 7])[0])
    }
}

fn given(n: usize, r: usize, p: usize, intercept: bool, seed: u64) -> DynamicFactorParams {
    let mut d = Draws(seed);
    let loadings = (0..n * r).map(|_| 0.8 * d.next()).collect();
    let intercepts = if intercept {
        (0..n).map(|_| d.next()).collect()
    } else {
        Vec::new()
    };
    let variances = (0..n).map(|i| 0.3 + 0.1 * i as f64).collect();
    // A stable VAR: small off-diagonal terms, the first lag's diagonal 0.6,
    // later lags' 0.15.
    let rp = r * p;
    let mut transition = vec![0.0; r * rp];
    for i in 0..r {
        for j in 0..rp {
            transition[i * rp + j] = if j == i {
                0.6
            } else if j % r == i {
                0.15
            } else {
                0.05 * d.next()
            };
        }
    }
    DynamicFactorParams {
        loadings,
        intercepts,
        variances,
        transition,
    }
}

fn cfg(n: usize, r: usize, p: usize, intercept: bool) -> DynamicFactorCfg {
    DynamicFactorCfg {
        n_targets: n,
        n_factors: r,
        factor_order: p,
        fit_intercept: intercept,
        params: None,
        smooth_lag: None,
        decay: Decay::Lam(1.0),
        min_weight: 0.0,
        max_state_bytes: None,
    }
}

/// `rows` rows from the model at `prm`, a share `missing` of the values
/// NaN.
fn simulate(
    prm: &DynamicFactorParams,
    s: &Shape,
    rows: usize,
    missing: f64,
    seed: u64,
) -> Vec<Vec<f64>> {
    let mut d = Draws(seed);
    let fit = prm.fit(s.n);
    let rp = s.rp();
    let mut x = vec![0.0; rp];
    let mut out = Vec::new();
    for t in 0..rows + 200 {
        let f: Vec<f64> = (0..s.r)
            .map(|i| (0..rp).map(|j| fit.tr[i * rp + j] * x[j]).sum::<f64>() + d.next())
            .collect();
        x.rotate_right(s.r);
        x[..s.r].copy_from_slice(&f);
        let y: Vec<f64> = (0..s.n)
            .map(|i| {
                let v = fit.mu[i]
                    + (0..s.r).map(|j| fit.lam[i * s.r + j] * f[j]).sum::<f64>()
                    + fit.s2[i].sqrt() * d.next();
                let u = (d.next() * 0.5).abs();
                if u < missing * 0.4 { f64::NAN } else { v }
            })
            .collect();
        if t >= 200 {
            out.push(y);
        }
    }
    out
}

fn as_opt(y: &[f64]) -> Vec<Option<f64>> {
    y.iter().map(|v| (!v.is_nan()).then_some(*v)).collect()
}

/// The transition as a dense `m x m` matrix.
fn dense_t(s: &Shape, tr: &[f64]) -> Vec<f64> {
    let (m, r, rp) = (s.m, s.r, s.rp());
    let mut t = vec![0.0; m * m];
    for i in 0..r {
        for j in 0..rp {
            t[i * m + j] = tr[i * rp + j];
        }
    }
    for i in 0..rp {
        t[(r + i) * m + i] = 1.0;
    }
    t
}

fn mm(a: &[f64], b: &[f64], n: usize, k: usize, m: usize) -> Vec<f64> {
    let mut o = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            o[i * m + j] = oracle::dot((0..k).map(|l| (a[i * k + l], b[l * m + j])));
        }
    }
    o
}

fn tr_of(a: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut o = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            o[j * n + i] = a[i * m + j];
        }
    }
    o
}

/// One step of the textbook filter: the innovation covariance `F = Z P⁻ Zᵀ
/// + H` of the observed series in full, its gain by faer's LU.
struct Dense {
    a: Vec<f64>,
    p: Vec<f64>,
    a_pred: Vec<f64>,
    p_pred: Vec<f64>,
}

fn dense_step(s: &Shape, fit: &Params, a: &[f64], p: &[f64], y: &[f64]) -> (Dense, Vec<f64>, f64) {
    let m = s.m;
    let t = dense_t(s, &fit.tr);
    let a_pred = mm(&t, a, m, m, 1);
    let mut p_pred = mm(&mm(&t, p, m, m, m), &tr_of(&t, m, m), m, m, m);
    for j in 0..s.r {
        p_pred[j * m + j] += 1.0;
    }
    let pred: Vec<f64> = (0..s.n)
        .map(|i| fit.mu[i] + oracle::dot((0..s.r).map(|j| (fit.lam[i * s.r + j], a_pred[j]))))
        .collect();
    let obs: Vec<usize> = (0..s.n).filter(|&i| !y[i].is_nan()).collect();
    let k = obs.len();
    if k == 0 {
        return (
            Dense {
                a: a_pred.clone(),
                p: p_pred.clone(),
                a_pred,
                p_pred,
            },
            pred,
            0.0,
        );
    }
    let mut z = vec![0.0; k * m];
    for (o, &i) in obs.iter().enumerate() {
        z[o * m..o * m + s.r].copy_from_slice(&fit.lam[i * s.r..(i + 1) * s.r]);
    }
    let zp = mm(&z, &p_pred, k, m, m);
    let mut f = mm(&zp, &tr_of(&z, k, m), k, m, k);
    for (o, &i) in obs.iter().enumerate() {
        f[o * k + o] += fit.s2[i];
    }
    let v: Vec<f64> = obs.iter().map(|&i| y[i] - pred[i]).collect();
    let ll = oracle::gaussian_log_density(&f, &v);
    // K = P⁻ Zᵀ F⁻¹: Kᵀ = F⁻¹ Z P⁻.
    let kt = oracle::solve_columns(&f, &zp, m);
    let k_ = tr_of(&kt, k, m);
    let av = mm(&k_, &v, m, k, 1);
    let a_new: Vec<f64> = a_pred.iter().zip(&av).map(|(x, y)| x + y).collect();
    let kzp = mm(&k_, &zp, m, k, m);
    let p_new: Vec<f64> = p_pred.iter().zip(&kzp).map(|(x, y)| x - y).collect();
    (
        Dense {
            a: a_new,
            p: p_new,
            a_pred,
            p_pred,
        },
        pred,
        ll,
    )
}

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: {got} against {want}"
    );
}

#[test]
fn the_start_is_the_stationary_covariance() {
    for (r, p) in [(1, 1), (2, 1), (2, 3), (3, 2)] {
        let s = Shape::new(r + 2, r, p, true);
        let prm = given(r + 2, r, p, true, 3);
        let p0 = filter::stationary(&s, &prm.transition).expect("a stable VAR");
        let t = dense_t(&s, &prm.transition);
        let mut fix = mm(
            &mm(&t, &p0, s.m, s.m, s.m),
            &tr_of(&t, s.m, s.m),
            s.m,
            s.m,
            s.m,
        );
        for j in 0..r {
            fix[j * s.m + j] += 1.0;
        }
        for (a, b) in p0.iter().zip(&fix) {
            close(*a, *b, 1e-12, "P = T P Tᵀ + Q");
        }
    }
    // A unit root is not stationary: refused as given, the identity as a start.
    let s = Shape::new(3, 1, 1, true);
    assert!(filter::stationary(&s, &[1.0]).is_none());
    assert_eq!(filter::start_cov(&s, &[1.0]), vec![1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn each_factors_variance_settles_on_its_own_scale() {
    // The first factor's variance is 1e20 beside a third one of 1 / (1 -
    // 0.81), whose last doublings are far under the first one's rounding.
    let s = Shape::new(5, 3, 1, true);
    let var = [0.0, 1e10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9];
    let p0 = filter::stationary(&s, &var).expect("a stable VAR");
    for (i, want) in [1.0 + 1e20, 1.0, 1.0 / 0.19].into_iter().enumerate() {
        // The factor now, and a row ago.
        for at in [i, 3 + i] {
            close(p0[at * s.m + at] / want, 1.0, 1e-14, "a factor's variance");
        }
    }
    // Its covariance with itself a row ago.
    close(p0[2 * s.m + 5], 0.9 / 0.19, 1e-14, "a lag's covariance");
}

#[test]
fn the_collapsed_filter_is_the_textbook_filter() {
    for (n, r, p, icpt, missing) in [
        (6, 2, 2, true, 0.0),
        (5, 1, 1, false, 0.3),
        (8, 3, 1, true, 0.5),
    ] {
        let s = Shape::new(n, r, p, icpt);
        let prm = given(n, r, p, icpt, 11);
        let fit = prm.fit(n);
        let ys = simulate(&prm, &s, 150, missing, 5);
        let mut model = DynamicFactor::new(DynamicFactorCfg {
            params: Some(prm.clone()),
            ..cfg(n, r, p, icpt)
        })
        .unwrap();
        let mut a = vec![0.0; s.m];
        let mut pm = filter::stationary(&s, &fit.tr).unwrap();
        let mut w = Work::default();
        let mut au = (Vec::new(), Vec::new());
        for y in &ys {
            let (d, pred, ll) = dense_step(&s, &fit, &a, &pm, y);
            filter::predict(&s, &fit, &a, &pm, &mut w);
            let lc = filter::update(&s, &fit, y, &mut w, &mut au.0, &mut au.1, true).unwrap();
            close(lc, ll, 1e-11, "log-likelihood");
            let out = model.step(&[], &as_opt(y), 1.0, 1.0);
            for (got, want) in out.pred[..n].iter().zip(&pred) {
                close(*got, *want, 1e-11, "prediction");
            }
            for j in 0..r {
                close(out.pred[n + j], d.a[j], 1e-10, "filtered factor");
            }
            for (x, y) in au.1.iter().zip(&d.p) {
                close(*x, *y, 1e-10, "filtered covariance");
            }
            a = d.a;
            pm = d.p;
        }
    }
}

#[test]
fn the_fixed_lag_smoother_is_the_whole_prefix_smoother() {
    let (n, r, p, lag) = (6, 2, 2, 4);
    let s = Shape::new(n, r, p, true);
    let prm = given(n, r, p, true, 21);
    let fit = prm.fit(n);
    let ys = simulate(&prm, &s, 60, 0.2, 9);
    let mut model = DynamicFactor::new(DynamicFactorCfg {
        params: Some(prm.clone()),
        smooth_lag: Some(lag),
        ..cfg(n, r, p, true)
    })
    .unwrap();
    let m = s.m;
    let mut a = vec![0.0; m];
    let mut pm = filter::stationary(&s, &fit.tr).unwrap();
    let mut hist: Vec<Dense> = Vec::new();
    let mut sm = crate::Smoothed::default();
    for (t, y) in ys.iter().enumerate() {
        model.label_next(ClockValue::I64(t as i64));
        let out = model.step(&[], &as_opt(y), 1.0, 1.0);
        let (d, _, _) = dense_step(&s, &fit, &a, &pm, y);
        a.clone_from(&d.a);
        pm.clone_from(&d.p);
        hist.push(d);
        assert!(model.smoothed_into(&mut sm));
        let got = &out.pred[n + r..n + 2 * r];
        if t < lag {
            assert!(got.iter().all(|v| v.is_nan()));
            assert!(!sm.emitted[0]);
            continue;
        }
        assert!(sm.emitted[0]);
        assert_eq!(sm.label[0], Some(ClockValue::I64((t - lag) as i64)));
        // The whole prefix's smoother back to row t − lag.
        let mut mean = hist[t].a.clone();
        for u in (t - lag..t).rev() {
            let t_ = dense_t(&s, &fit.tr);
            // J = P_u Tᵀ (P⁻_{u+1})⁻¹: Jᵀ = (P⁻)⁻¹ T P_u.
            let jt = oracle::solve_columns(&hist[u + 1].p_pred, &mm(&t_, &hist[u].p, m, m, m), m);
            let j = tr_of(&jt, m, m);
            let dlt: Vec<f64> = mean
                .iter()
                .zip(&hist[u + 1].a_pred)
                .map(|(x, y)| x - y)
                .collect();
            let step = mm(&j, &dlt, m, m, 1);
            mean = hist[u].a.iter().zip(&step).map(|(x, y)| x + y).collect();
        }
        for k in 0..r {
            close(got[k], mean[k], 1e-9, "smoothed factor");
        }
    }
}

#[test]
fn a_read_without_the_step_is_the_steps_read() {
    let (n, r, p) = (5, 2, 1);
    let prm = given(n, r, p, true, 2);
    let s = Shape::new(n, r, p, true);
    let ys = simulate(&prm, &s, 30, 0.2, 3);
    let mut model = DynamicFactor::new(DynamicFactorCfg {
        params: Some(prm),
        smooth_lag: Some(2),
        ..cfg(n, r, p, true)
    })
    .unwrap();
    for y in &ys {
        let read = model.predict_with(&[], &as_opt(y), 1.0);
        let before = model.clone();
        let out = model.step(&[], &as_opt(y), 1.0, 1.0);
        for k in 0..n + r {
            assert_eq!(read.pred[k].to_bits(), out.pred[k].to_bits());
        }
        // The smoothed slots are a learned row's alone.
        assert!(read.pred[n + r..].iter().all(|v| v.is_nan()));
        // The read moved nothing.
        assert_eq!(before.predict(&[], 1.0).pred.len(), n + 2 * r);
    }
}

#[test]
fn a_row_of_weight_zero_teaches_nothing_and_moves_no_clock() {
    let (n, r, p) = (6, 2, 1);
    let prm = given(n, r, p, true, 4);
    let s = Shape::new(n, r, p, true);
    let ys = simulate(&prm, &s, 900, 0.1, 6);
    let decayed = DynamicFactorCfg {
        decay: Decay::Halflife(400.0),
        ..cfg(n, r, p, true)
    };
    let mut with = DynamicFactor::new(decayed.clone()).unwrap();
    let mut without = DynamicFactor::new(decayed).unwrap();
    for (t, y) in ys.iter().enumerate() {
        let a = with.step(&[], &as_opt(y), 1.0, 1.0);
        let b = without.step(&[], &as_opt(y), 1.0, 1.0);
        for (x, z) in a.pred.iter().zip(&b.pred) {
            assert!(x.to_bits() == z.to_bits() || (x - z).abs() <= 1e-9 * (1.0 + z.abs()));
        }
        if t % 7 == 3 {
            // A zero-weight row of no clock step, then the next row's step
            // as it was: nothing learned, nothing moved.
            let before = with.clone();
            let z = with.step(&[], &as_opt(&ys[(t + 1) % ys.len()]), 0.0, 0.0);
            assert_eq!(z.n_eff.to_bits(), before.w.to_bits());
            assert_eq!(
                rmp_serde::to_vec_named(&with.state()).unwrap(),
                rmp_serde::to_vec_named(&before.state()).unwrap()
            );
        }
    }
    assert!(with.started(), "the start is accepted on data with factors");
    // A zero-weight row with a clock step decays as the step would, once the
    // next row is learned; the weight reads the decay at once.
    let mut a = with.clone();
    let mut b = with.clone();
    a.step(&[], &as_opt(&ys[0]), 3.0, 0.0);
    a.step(&[], &as_opt(&ys[1]), 2.0, 1.0);
    b.step(&[], &as_opt(&ys[1]), 5.0, 1.0);
    close(a.w, b.w, 1e-14, "weight after a gap of weight 0");
    for (x, y) in a.stats.aa.iter().zip(&b.stats.aa) {
        close(*x, *y, 1e-12, "statistics after a gap of weight 0");
    }
    // The decay's two factors and its one round apart in the last bit.
    for (x, y) in a.a.iter().zip(&b.a) {
        close(*x, *y, 1e-12, "the filter after a gap of weight 0");
    }
}

#[test]
fn the_start_waits_on_independent_series_and_takes_common_factors() {
    let (n, r, p) = (8, 2, 1);
    let s = Shape::new(n, r, p, true);
    // Independent series: loadings 0.
    let null = DynamicFactorParams {
        loadings: vec![0.0; n * r],
        ..given(n, r, p, true, 8)
    };
    let ys = simulate(&null, &s, 1500, 0.0, 12);
    let mut model = DynamicFactor::new(cfg(n, r, p, true)).unwrap();
    let mut reasons = Vec::new();
    let (mut tries, mut next) = (0, 0);
    for y in &ys {
        let out = model.step(&[], &as_opt(y), 1.0, 1.0);
        reasons.push(out.withheld);
        assert!(out.pred.iter().all(|v| v.is_nan()));
        // A try at each doubling of the rows, so 1,500 rows take under a
        // dozen; a start that tried every row would take hours here.
        let due = model.start.as_ref().unwrap().next_try;
        tries += u32::from(due != next);
        next = due;
        assert!(tries <= 12);
    }
    assert!(!model.started());
    assert_eq!(reasons[0], Reason::WarmRows);
    assert!(
        reasons.contains(&Reason::NotIdentified),
        "{:?}",
        reasons[reasons.len() - 1]
    );
    // With factors: accepted, and the common component near the true one.
    let prm = given(n, r, p, true, 8);
    let fit = prm.fit(n);
    let ys = simulate(&prm, &s, 3000, 0.05, 14);
    let mut model = DynamicFactor::new(cfg(n, r, p, true)).unwrap();
    let mut truth = DynamicFactor::new(DynamicFactorCfg {
        params: Some(prm.clone()),
        ..cfg(n, r, p, true)
    })
    .unwrap();
    let mut started_at = None;
    let (mut err, mut size) = (0.0, 0.0);
    for (t, y) in ys.iter().enumerate() {
        let out = model.step(&[], &as_opt(y), 1.0, 1.0);
        let want = truth.step(&[], &as_opt(y), 1.0, 1.0);
        if model.started() && started_at.is_none() {
            started_at = Some(t);
        }
        if t >= 1000 {
            // The common components after the update: Λ a_f.
            let got_f = &out.pred[n..n + r];
            let want_f = &want.pred[n..n + r];
            let lam = &model.fit().unwrap().lam;
            for i in 0..n {
                let g: f64 = (0..r).map(|j| lam[i * r + j] * got_f[j]).sum();
                let w: f64 = (0..r).map(|j| fit.lam[i * r + j] * want_f[j]).sum();
                err += (g - w).powi(2);
                size += w * w;
            }
        }
    }
    let started_at = started_at.expect("the start is accepted");
    assert!(started_at < 1000, "accepted at row {started_at}");
    let rel = (err / size).sqrt();
    assert!(rel < 0.25, "the common component's relative error is {rel}");
}

#[test]
fn a_break_restarts_the_filter_and_keeps_the_fit() {
    let (n, r, p) = (5, 2, 2);
    let prm = given(n, r, p, true, 5);
    let s = Shape::new(n, r, p, true);
    let ys = simulate(&prm, &s, 40, 0.0, 7);
    let mk = || {
        DynamicFactor::new(DynamicFactorCfg {
            params: Some(prm.clone()),
            smooth_lag: Some(3),
            ..cfg(n, r, p, true)
        })
        .unwrap()
    };
    let mut model = mk();
    for y in &ys[..20] {
        model.step(&[], &as_opt(y), 1.0, 1.0);
    }
    model.clear_lags();
    let mut fresh = mk();
    for y in &ys[20..] {
        let a = model.step(&[], &as_opt(y), 1.0, 1.0);
        let b = fresh.step(&[], &as_opt(y), 1.0, 1.0);
        for (x, z) in a.pred.iter().zip(&b.pred) {
            assert_eq!(x.to_bits(), z.to_bits());
        }
    }
}

#[test]
fn the_state_restores_and_continues_to_the_bit() {
    let (n, r, p) = (6, 2, 1);
    let prm = given(n, r, p, true, 6);
    let s = Shape::new(n, r, p, true);
    let ys = simulate(&prm, &s, 400, 0.1, 8);
    for smooth in [None, Some(3)] {
        let mut model = DynamicFactor::new(DynamicFactorCfg {
            smooth_lag: smooth,
            decay: Decay::Halflife(500.0),
            ..cfg(n, r, p, true)
        })
        .unwrap();
        for (t, y) in ys.iter().enumerate() {
            if t % 50 == 7 {
                let bytes = rmp_serde::to_vec_named(&model.state()).unwrap();
                let mut back =
                    DynamicFactor::restore(&rmp_serde::from_slice::<State>(&bytes).unwrap())
                        .unwrap();
                assert_eq!(rmp_serde::to_vec_named(&back.state()).unwrap(), bytes);
                let mut copy = model.clone();
                for y2 in &ys[t..(t + 30).min(ys.len())] {
                    let a = copy.step(&[], &as_opt(y2), 1.0, 1.0);
                    let b = back.step(&[], &as_opt(y2), 1.0, 1.0);
                    for (x, z) in a.pred.iter().zip(&b.pred) {
                        assert_eq!(x.to_bits(), z.to_bits());
                    }
                }
            }
            model.label_next(ClockValue::I64(t as i64));
            model.step(&[], &as_opt(y), 1.0, 1.0);
        }
        assert!(model.started());
    }
}

#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let (n, r, p) = (5, 2, 1);
    let mut model = DynamicFactor::new(cfg(n, r, p, true)).unwrap();
    let s = Shape::new(n, r, p, true);
    for y in simulate(&given(n, r, p, true, 1), &s, 50, 0.0, 2) {
        model.step(&[], &as_opt(&y), 1.0, 1.0);
    }
    let mut bad = model.clone();
    bad.wt.pop();
    assert!(DynamicFactor::restore(&bad.state()).is_err());
    let mut bad = model.clone();
    bad.stats.aa.pop();
    assert!(DynamicFactor::restore(&bad.state()).is_err());
    let each: [fn(&mut em::Stats) -> &mut Vec<f64>; 9] = [
        |s| &mut s.vi,
        |s| &mut s.ybar,
        |s| &mut s.fbar,
        |s| &mut s.cyf,
        |s| &mut s.myy,
        |s| &mut s.gff,
        |s| &mut s.rss,
        |s| &mut s.lev,
        |s| &mut s.sqi,
    ];
    for of in each {
        let mut bad = model.clone();
        of(&mut bad.stats).pop();
        assert!(DynamicFactor::restore(&bad.state()).is_err());
    }
    let mut bad = model.clone();
    bad.ring = Some(smooth::Ring::new(2));
    assert!(DynamicFactor::restore(&bad.state()).is_err());
    assert!(DynamicFactor::restore(&model.state()).is_ok());
}

#[test]
fn settings_that_cannot_run_are_refused() {
    let ok = cfg(5, 2, 1, true);
    assert!(DynamicFactor::new(ok.clone()).is_ok());
    for bad in [
        DynamicFactorCfg {
            n_targets: 1,
            n_factors: 1,
            ..ok.clone()
        },
        DynamicFactorCfg {
            n_factors: 5,
            ..ok.clone()
        },
        DynamicFactorCfg {
            n_factors: 0,
            ..ok.clone()
        },
        DynamicFactorCfg {
            factor_order: 0,
            ..ok.clone()
        },
        DynamicFactorCfg {
            smooth_lag: Some(0),
            ..ok.clone()
        },
        DynamicFactorCfg {
            min_weight: -1.0,
            ..ok.clone()
        },
        DynamicFactorCfg {
            max_state_bytes: Some(1000),
            ..ok.clone()
        },
        DynamicFactorCfg {
            params: Some(given(5, 2, 1, true, 1)),
            decay: Decay::Halflife(10.0),
            ..ok.clone()
        },
        DynamicFactorCfg {
            params: Some(DynamicFactorParams {
                transition: vec![1.0, 0.0, 0.0, 1.0],
                ..given(5, 2, 1, true, 1)
            }),
            ..ok.clone()
        },
        DynamicFactorCfg {
            params: Some(DynamicFactorParams {
                variances: vec![0.0; 5],
                ..given(5, 2, 1, true, 1)
            }),
            ..ok.clone()
        },
        DynamicFactorCfg {
            params: Some(given(5, 2, 1, false, 1)),
            ..ok.clone()
        },
    ] {
        assert!(DynamicFactor::new(bad.clone()).is_err(), "{bad:?}");
    }
    // The flat vector in statsmodels' order.
    let flat: Vec<f64> = (0..DynamicFactorParams::flat_len(3, 1, 2, true))
        .map(|v| v as f64)
        .collect();
    let prm = DynamicFactorParams::from_flat(&flat, 3, 1, 2, true).unwrap();
    assert_eq!(prm.loadings, vec![0.0, 1.0, 2.0]);
    assert_eq!(prm.intercepts, vec![3.0, 4.0, 5.0]);
    assert_eq!(prm.variances, vec![6.0, 7.0, 8.0]);
    assert_eq!(prm.transition, vec![9.0, 10.0]);
    assert!(DynamicFactorParams::from_flat(&flat[1..], 3, 1, 2, true).is_none());
}

#[test]
fn the_state_holds_its_stated_bytes() {
    let c = cfg(100, 3, 2, true);
    let fixed = c.fixed_bytes().unwrap();
    // 8 (n r + 2n + r² p) + 8 (m + m²) + 8 (n + 2)
    //   + 8 ((m + 1)² + n (2r + 6 + r (r + 1) / 2) + 1).
    let (n, r, p, m) = (100u64, 3u64, 2u64, 9u64);
    let want = 8 * (n * r + 2 * n + r * r * p)
        + 8 * (m + m * m)
        + 8 * (n + 2)
        + 8 * ((m + 1) * (m + 1) + n * (2 * r + 6 + r * (r + 1) / 2) + 1);
    assert_eq!(fixed, want);
    assert_eq!(fixed, 20_888);
    // The formula is the numbers the model holds.
    for (n, r, p, icpt) in [(100, 3, 2, true), (6, 1, 1, false), (9, 5, 1, true)] {
        let c = cfg(n, r, p, icpt);
        let m = DynamicFactor::new(c.clone()).unwrap();
        let held = [
            &m.prm.lam,
            &m.prm.mu,
            &m.prm.s2,
            &m.prm.tr,
            &m.a,
            &m.p,
            &m.wt,
            &m.stats.aa,
            &m.stats.vi,
            &m.stats.ybar,
            &m.stats.fbar,
            &m.stats.cyf,
            &m.stats.myy,
            &m.stats.gff,
            &m.stats.rss,
            &m.stats.lev,
            &m.stats.sqi,
        ]
        .iter()
        .map(|v| v.len() as u64)
        .sum::<u64>()
            // The shared weight, the pending decay and the squared weights.
            + 3;
        assert_eq!(c.fixed_bytes(), Some(8 * held), "n {n}, r {r}, p {p}");
    }
}
