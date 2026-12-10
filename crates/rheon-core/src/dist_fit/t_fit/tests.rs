use super::*;
use crate::Decay;
use crate::dist_fit::trusted::TRUST_RADIUS2;
use crate::dist_fit::{DistFamily, DistFit, DistFitCfg, DistWithheld};
use crate::model::{OnlineModel, State, Step};

fn cfg(half_life: f64) -> DistFitCfg {
    DistFitCfg {
        n_targets: 1,
        family: DistFamily::StudentT,
        decay: Decay::Halflife(half_life),
        min_weight: 0.0,
        quantiles: vec![0.01, 0.5, 0.95],
        es_levels: vec![0.05],
        floc: None,
        max_state_bytes: None,
        resolution: None,
    }
}

/// A seeded uniform on (0, 1).
struct Lcg(u64);

impl Lcg {
    fn u(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * self.u().ln()).sqrt() * (std::f64::consts::TAU * self.u()).cos()
    }
    /// Student's t of integer `nu` degrees of freedom (0: the normal).
    fn t(&mut self, nu: u32) -> f64 {
        let z = self.normal();
        if nu == 0 {
            return z;
        }
        let chi: f64 = (0..nu).map(|_| self.normal().powi(2)).sum();
        z / (chi / f64::from(nu)).sqrt()
    }
}

fn t_rows(n: usize, seed: u64, nu: u32, loc: f64, scale: f64) -> Vec<f64> {
    let mut r = Lcg(seed);
    (0..n).map(|_| loc + scale * r.t(nu)).collect()
}

fn bits(s: &Step) -> Vec<u64> {
    s.pred.iter().map(|v| v.to_bits()).collect()
}

/// The gradient of the whole weighted log likelihood at `θ` over `rows`
/// (value, weight already decayed), and its information `Σ ω I`.
fn exact_gradient(rows: &[(f64, f64)], theta: &[f64; 3]) -> ([f64; 3], [f64; 6]) {
    let mut g = [0.0; 3];
    let mut h = [0.0; 6];
    for &(y, om) in rows {
        let e = eval(y, theta).unwrap();
        for (gk, ek) in g.iter_mut().zip(&e.g) {
            *gk += om * ek;
        }
        axpy(&mut h, om, &e.exp);
    }
    (g, h)
}

/// A long t stream: the fit near the truth, its tail identified, and the
/// fit a stationary point of the whole weighted likelihood to within a
/// small part of the noise: the exact gradient's decrement against the
/// bound the convergence test holds the surrogate's to.
#[test]
fn a_long_t_stream_is_fitted_near_the_truth_and_the_maximum() {
    let hl = 3000.0;
    let ys = t_rows(30_000, 21, 5, 2.0, 0.5);
    let mut m = DistFit::new(cfg(hl)).unwrap();
    for &y in &ys {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.withheld(0), None);
    let (loc, scale) = m.params(0);
    let df = m.df(0).unwrap();
    assert!((loc - 2.0).abs() < 0.03, "{loc}");
    assert!((scale - 0.5).abs() < 0.03, "{scale}");
    assert!((df - 5.0).abs() < 1.5, "{df}");
    let lam = Decay::Halflife(hl).factor(1.0);
    let n = ys.len();
    let rows: Vec<(f64, f64)> = ys
        .iter()
        .enumerate()
        .map(|(i, &y)| (y, lam.powi((n - 1 - i) as i32)))
        .collect();
    let theta = m.t[0].theta().unwrap();
    let (g, h) = exact_gradient(&rows, &theta);
    let step = chol_solve(&full(&h), &g, [true; 3]).unwrap();
    let dec: f64 = (0..3).map(|k| step[k] * g[k]).sum();
    let w: f64 = rows.iter().map(|r| r.1).sum();
    let w2: f64 = rows.iter().map(|r| r.1 * r.1).sum();
    // Measured 0.0027 against a noise bound of 3.9: held at a twentieth of
    // the bound.
    assert!(dec < 0.05 * w2 / w * CHI2_95[2], "{dec}");
}

fn theta(m: &DistFit) -> [f64; 3] {
    m.t[0].theta().unwrap()
}

/// The exact decrement of the whole weighted likelihood at the fit, over
/// `ys` at unit weights and the decay `lam` a row.
fn exact_decrement(ys: &[f64], lam: f64, th: &[f64; 3]) -> (f64, f64) {
    let n = ys.len();
    let rows: Vec<(f64, f64)> = ys
        .iter()
        .enumerate()
        .map(|(i, &y)| (y, lam.powi((n - 1 - i) as i32)))
        .collect();
    let (g, h) = exact_gradient(&rows, th);
    let step = chol_solve(&full(&h), &g, [true; 3]).unwrap();
    let w: f64 = rows.iter().map(|r| r.1).sum();
    let w2: f64 = rows.iter().map(|r| r.1 * r.1).sum();
    ((0..3).map(|k| step[k] * g[k]).sum(), w2 / w)
}

/// One row far out on near-normal data moves the tail about as far as the
/// whole likelihood says, not as far as the score's `z⁴` would throw a
/// single Fisher step (0.33 for the first, by `(z⁴ − 2z² − 1)/4` over the
/// rows' information `1.5 W`, and the bound for the others): the fit stays
/// near the maximum after it.
#[test]
fn an_outlier_moves_the_tail_no_further_than_the_likelihood() {
    let mut ys = t_rows(2000, 5, 0, 0.0, 1.0);
    let mut m = DistFit::new(cfg(f64::INFINITY)).unwrap();
    for &y in &ys {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    for out in [8.0, 30.0, 1e3] {
        m.step(&[], &[Some(out)], 1.0, 1.0);
        ys.push(out);
        let th = theta(&m);
        let (dec, noise) = exact_decrement(&ys, 1.0, &th);
        assert!(th[2] < 0.5, "{out}: {th:?}");
        // Inside the likelihood's 95% region about its maximum, but for a
        // value a thousand standard deviations out, which a quadratic of
        // the rows before it cannot carry: measured 2.2, 3.9 and 8.6.
        if out < 100.0 {
            assert!(dec < noise * CHI2_95[2], "{out}: {dec}");
        }
    }
}

/// Normal data: the tail is seldom told from the normal's, and while it is
/// not, `loc` and `scale` report and nothing that reads the tail does.
#[test]
fn a_normal_stream_leaves_the_tail_unidentified() {
    let mut identified = 0;
    for seed in 0..20 {
        let ys = t_rows(3000, 100 + seed, 0, 1.0, 2.0);
        let mut m = DistFit::new(cfg(1000.0)).unwrap();
        for &y in &ys {
            m.step(&[], &[Some(y)], 1.0, 1.0);
        }
        let s = m.predict_with(&[], &[Some(1.0)], 1.0);
        match m.withheld(0) {
            Some(DistWithheld::ShapeUnidentified) => {
                assert!(s.pred[0].is_finite() && s.pred[1].is_finite());
                assert!(s.pred[2..].iter().all(|v| v.is_nan()));
            }
            None => identified += 1,
            other => {
                let th = m.t[0].theta().unwrap();
                let (d, n) = exact_decrement(&ys, Decay::Halflife(1000.0).factor(1.0), &th);
                panic!("{seed}: {other:?} theta {th:?} exact dec {d} noise {n}");
            }
        }
        let (loc, scale) = m.params(0);
        assert!(
            (loc - 1.0).abs() < 0.2 && (scale - 2.0).abs() < 0.2,
            "{loc} {scale}"
        );
    }
    assert!(identified <= 4, "{identified} of 20");
}

/// The standard error of `ln scale` at the start's fit `th` over `rows`
/// (value, decayed weight), by `crate::oracle`'s LU on the expected
/// information of the coordinates the maximum leaves free (the tail held at
/// a bound its score pushes out of), at the rows' Kish ratio.
fn start_se(rows: &[(f64, f64)], th: &[f64; 3], floc: bool) -> f64 {
    let (g, h) = exact_gradient(rows, th);
    let w: f64 = rows.iter().map(|r| r.1).sum();
    let kappa: f64 = rows.iter().map(|r| (r.1 / w) * (r.1 / w)).sum();
    let held = (th[2] <= 0.0 && g[2] <= 0.0) || (th[2] >= ETA_MAX && g[2] >= 0.0);
    let keep: Vec<usize> = (0..3)
        .filter(|&k| !(k == 0 && floc) && !(k == 2 && held))
        .collect();
    let hf = full(&h);
    let m: Vec<f64> = keep
        .iter()
        .flat_map(|&i| keep.iter().map(move |&j| hf[i][j] / w))
        .collect();
    let e: Vec<f64> = keep.iter().map(|&k| f64::from(u8::from(k == 1))).collect();
    let x = crate::oracle::solve(&m, &e);
    let at = keep.iter().position(|&k| k == 1).unwrap();
    (x[at] * kappa).sqrt()
}

/// Before the start every slot is withheld with its reason. The start is
/// the maximum of the buffered rows' weighted likelihood, taken on the first
/// row at which its own information pins `ln scale` to a standard error of
/// 1/4 and its 95% region lies inside the trust radius: on that row the fit
/// is a stationary point of every row learned and both hold, and on the row
/// before it one of them failed at the maximum of the rows then held.
#[test]
fn the_start_waits_for_a_variance_and_its_precision() {
    let mut m = DistFit::new(cfg(f64::INFINITY)).unwrap();
    assert_eq!(m.withheld(0), Some(DistWithheld::NoWeight));
    m.step(&[], &[Some(1.0)], 1.0, 1.0);
    m.step(&[], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.withheld(0), Some(DistWithheld::DegenerateVariance));
    let ys = t_rows(400, 77, 3, 1.0, 2.0);
    let mut held: Vec<f64> = vec![1.0, 1.0];
    let mut before = m.t[0].clone();
    for &y in &ys {
        before = m.t[0].clone();
        let s = m.step(&[], &[Some(y)], 1.0, 1.0);
        held.push(y);
        assert!(s.pred.iter().all(|v| v.is_nan()));
        if m.t[0].started() {
            break;
        }
        assert_eq!(m.withheld(0), Some(DistWithheld::NotConverged));
    }
    assert!(m.t[0].started());
    let rows: Vec<(f64, f64)> = held.iter().map(|&y| (y, 1.0)).collect();
    let th = theta(&m);
    // the buffer's maximum: its decrement a vanishing part of one row's
    let (g, h) = exact_gradient(&rows, &th);
    let step = chol_solve(&full(&h), &g, [true, true, th[2] > 0.0]).unwrap();
    let dec: f64 = (0..3).map(|k| step[k] * g[k]).sum();
    assert!(dec < 1e-6, "{dec}");
    assert!(start_se(&rows, &th, false) <= 0.25);
    // one row fewer: its own maximum was not yet pinned
    let mut b = before.start.clone();
    let (th0, _) = b
        .fit(&TLikelihood, None)
        .map_or((None, ()), |(t, _)| (Some(t), ()));
    assert!(th0.is_none(), "the start would have come a row earlier");
    // the row before, one of the two conditions failed: the standard error,
    // or the start's 95% region (`χ²_p Σω²/W²` per unit weight, `p` the
    // free coordinates) inside the trust radius
    let n = (rows.len() - 1) as f64;
    let held = |th: &[f64; 3]| {
        let (g, _) = exact_gradient(&rows[..rows.len() - 1], th);
        (th[2] <= 0.0 && g[2] <= 0.0) || (th[2] >= ETA_MAX && g[2] >= 0.0)
    };
    let wide = |th: &[f64; 3], n: f64| {
        let p = if held(th) { 2 } else { 3 };
        CHI2_95[p - 1] / n > TRUST_RADIUS2
    };
    // (where the try before reached no maximum, there is none to read)
    if b.cand.len() == 3 {
        let th0: [f64; 3] = std::array::from_fn(|k| b.cand[k]);
        let se0 = start_se(&rows[..rows.len() - 1], &th0, false);
        assert!(se0 > 0.25 || wide(&th0, n), "{se0}");
    }
    assert!(!wide(&th, n + 1.0));
    // The start is the anchor with no trusted rows: not converged until the
    // rows learned since hold half the weight.
    let st = m.t[0].fit.as_ref().unwrap();
    assert_eq!((st.anchor, st.w_t), (th, 0.0));
    assert_eq!(m.withheld(0), Some(DistWithheld::NotConverged));
    assert_eq!(m.t[0].start, Start::default(), "the start frees its buffer");
}

/// The start against its definition on a heavy-tailed stream under decay
/// and unequal weights, about the mean and about a fixed location: a
/// stationary point of the weighted likelihood of every row learned, each
/// at its decayed weight, with the Kish ratio of those weights.
#[test]
fn the_start_is_the_maximum_of_the_rows_learned() {
    for floc in [None, Some(0.3)] {
        let ys = t_rows(400, 9, 2, 0.5, 1.0);
        let c = DistFitCfg { floc, ..cfg(25.0) };
        let lam = c.decay.factor(1.0);
        let mut m = DistFit::new(c).unwrap();
        let mut n = 0;
        for (i, &y) in ys.iter().enumerate() {
            let w = 0.5 + (i % 3) as f64;
            m.step(&[], &[Some(y)], 1.0, w);
            n = i + 1;
            if m.t[0].started() {
                break;
            }
        }
        let om: Vec<f64> = (0..n)
            .map(|i| (0.5 + (i % 3) as f64) * lam.powi((n - 1 - i) as i32))
            .collect();
        let rows: Vec<(f64, f64)> = ys[..n].iter().copied().zip(om.iter().copied()).collect();
        let th = theta(&m);
        if let Some(f) = floc {
            assert_eq!(th[0], f);
        }
        let (g, h) = exact_gradient(&rows, &th);
        let free = [floc.is_none(), true, th[2] > 0.0];
        let step = chol_solve(&full(&h), &g, free).unwrap();
        let dec: f64 = (0..3).map(|k| step[k] * g[k]).sum();
        let w: f64 = om.iter().sum();
        let kappa: f64 = om.iter().map(|o| (o / w) * (o / w)).sum();
        assert!(dec < 1e-6 * kappa * w * 4.0, "{floc:?}: {dec}");
        assert!((m.t[0].kappa - kappa).abs() < 1e-12 * kappa, "{floc:?}");
        assert!(start_se(&rows, &th, floc.is_some()) <= 0.25);
    }
}

fn cfg2(floc: Option<f64>) -> DistFitCfg {
    DistFitCfg {
        n_targets: 2,
        floc,
        ..cfg(60.0)
    }
}

/// Two targets of t draws, irregular clock deltas, unequal weights, a few
/// rows of weight 0, the second target absent on every fifth row.
fn stream(n: usize, seed: u64) -> Vec<(Vec<Option<f64>>, f64, f64)> {
    let mut r = Lcg(seed);
    (0..n)
        .map(|i| {
            let y = vec![
                Some(1.0 + 0.5 * r.t(4)),
                (i % 5 != 4).then(|| -2.0 + 3.0 * r.t(3)),
            ];
            let d = 0.5 + r.u();
            let w = if i % 17 == 16 { 0.0 } else { 0.25 + r.u() };
            (y, d, w)
        })
        .collect()
}

/// Every output of a row is read from the fit before it, under both
/// locations, and each slot is its definition at that fit.
#[test]
fn every_output_is_out_of_sample_and_its_definition() {
    for floc in [None, Some(1.0)] {
        let c = cfg2(floc);
        let mut m = DistFit::new(c.clone()).unwrap();
        let mut seen = [0usize; 3];
        for (y, d, w) in stream(600, 3) {
            let before = m.predict_with(&[], &y, d);
            let reasons: Vec<_> = (0..2).map(|j| m.withheld(j)).collect();
            let normals: Vec<_> = (0..2).map(|j| m.normal_params(j)).collect();
            let params: Vec<_> = (0..2).map(|j| (m.params(j), m.df(j))).collect();
            let etas: Vec<_> = (0..2).map(|j| m.t[j].theta().map(|t| t[2])).collect();
            let s = m.step(&[], &y, d, w);
            assert_eq!(bits(&before), bits(&s));
            for (j, slots) in s.pred.chunks(c.slots()).enumerate() {
                match reasons[j] {
                    None => {
                        seen[0] += 1;
                        let ((loc, scale), df) = (params[j].0, params[j].1.unwrap());
                        let eta = etas[j].unwrap();
                        assert_eq!(slots[..3], [loc, scale, df]);
                        if let Some(l) = floc {
                            assert_eq!(loc, l);
                        }
                        for (k, p) in c.quantiles.iter().enumerate() {
                            let want = loc + scale * student_t::ppf(*p, eta);
                            assert_eq!(slots[3 + k].to_bits(), want.to_bits());
                        }
                        let es = loc + scale * student_t::lower_es(0.05, eta);
                        assert_eq!(slots[6].to_bits(), es.to_bits());
                        if let Some(v) = y[j] {
                            let z = (v - loc) / scale;
                            assert_eq!(slots[7], student_t::cdf(z, eta));
                            let ls = student_t::log_density(z, eta) - scale.ln();
                            assert!((slots[8] - ls).abs() < 1e-14 * ls.abs().max(1.0));
                        } else {
                            assert!(slots[7].is_nan() && slots[8].is_nan());
                        }
                    }
                    Some(DistWithheld::ShapeUnidentified) => {
                        seen[1] += 1;
                        // the normal's fit, which the shape cannot be told from
                        let (nl, ns) = normals[j];
                        assert_eq!(slots[..2], [nl, ns]);
                        assert!(slots[2..].iter().all(|v| v.is_nan()));
                    }
                    Some(_) => {
                        seen[2] += 1;
                        assert!(slots.iter().all(|v| v.is_nan()));
                    }
                }
            }
        }
        assert!(seen.iter().all(|n| *n > 10), "{floc:?}: {seen:?}");
    }
}

/// The stream in pieces, saved and restored through msgpack between them,
/// gives the rows of one piece to the bit, before, at and after the start.
#[test]
fn chunks_and_a_save_between_them_change_nothing() {
    for floc in [None, Some(-0.5)] {
        let rows = stream(400, 4);
        let mut whole = DistFit::new(cfg2(floc)).unwrap();
        let want: Vec<Step> = rows
            .iter()
            .map(|(y, d, w)| whole.step(&[], y, *d, *w))
            .collect();
        for cut in [1, 10, 25, 200, 399] {
            let mut m = DistFit::new(cfg2(floc)).unwrap();
            let mut got: Vec<Step> = rows[..cut]
                .iter()
                .map(|(y, d, w)| m.step(&[], y, *d, *w))
                .collect();
            let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
            let state: State = rmp_serde::from_slice(&bytes).unwrap();
            let mut m = DistFit::restore(&state).unwrap();
            got.extend(rows[cut..].iter().map(|(y, d, w)| m.step(&[], y, *d, *w)));
            for (a, b) in want.iter().zip(&got) {
                assert_eq!(bits(a), bits(b), "cut at {cut}");
            }
            assert_eq!(m, whole);
        }
    }
}

/// A row of weight 0 learns nothing whatever its value, before and after
/// the start: the fit does not move, and every weight ages by the decay.
#[test]
fn a_zero_weight_row_learns_nothing() {
    let rows = stream(300, 5);
    for upto in [0, 5, 300] {
        let mut m = DistFit::new(cfg2(None)).unwrap();
        for (y, d, w) in &rows[..upto] {
            m.step(&[], y, *d, *w);
        }
        let mut a = m.clone();
        a.step(&[], &[Some(1e9), Some(-1e9)], 2.0, 0.0);
        let lam = cfg2(None).decay.factor(2.0);
        for j in 0..2 {
            assert_eq!(a.t[j].theta(), m.t[j].theta());
            assert_eq!(a.t[j].kappa.to_bits(), m.t[j].kappa.to_bits());
            let mut aged = m.t[j].start.clone();
            aged.decay(lam);
            assert_eq!(a.t[j].start, aged);
            if let (Some(x), Some(y)) = (&a.t[j].fit, &m.t[j].fit) {
                assert_eq!(x.anchor, y.anchor);
                assert_eq!(x.w_t.to_bits(), (y.w_t * lam).to_bits());
                assert_eq!(x.g_t, y.g_t.map(|v| v * lam));
            }
        }
        assert_eq!(a.n_eff(), m.n_eff() * lam);
    }
}

/// A constant target is a variance of 0: withheld, never divided by, and
/// the t never started on it.
#[test]
fn a_constant_target_is_withheld_not_divided_by() {
    let mut m = DistFit::new(cfg(30.0)).unwrap();
    for _ in 0..200 {
        let s = m.step(&[], &[Some(0.25)], 1.0, 1.0);
        assert!(s.pred.iter().all(|v| v.is_nan()));
    }
    assert_eq!(m.withheld(0), Some(DistWithheld::DegenerateVariance));
    assert!(!m.t[0].started());
}

/// A fixed location stays where it is set, and the scale and tail are
/// fitted about it.
#[test]
fn a_fixed_location_is_held() {
    let ys = t_rows(20_000, 8, 5, 0.0, 1.5);
    let mut m = DistFit::new(DistFitCfg {
        floc: Some(0.0),
        ..cfg(4000.0)
    })
    .unwrap();
    for &y in &ys {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    let (loc, scale) = m.params(0);
    assert_eq!(loc, 0.0);
    assert!((scale - 1.5).abs() < 0.08, "{scale}");
    assert!((m.df(0).unwrap() - 5.0).abs() < 1.5, "{:?}", m.df(0));
    assert_eq!(m.withheld(0), None);
}

/// A saved state whose t sums are missing, or present under the normal,
/// or whose tail is out of its bounds, is refused.
#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let mut m = DistFit::new(cfg2(None)).unwrap();
    for (y, d, w) in stream(100, 6) {
        m.step(&[], &y, d, w);
    }
    let mut bad = m.clone();
    bad.t.pop();
    assert!(DistFit::restore(&bad.state()).is_err());
    let mut bad = m.clone();
    bad.cfg.family = DistFamily::Normal;
    assert!(DistFit::restore(&bad.state()).is_err());
    let mut bad = m.clone();
    bad.t[0].fit.as_mut().unwrap().theta[2] = 1.5;
    assert!(DistFit::restore(&bad.state()).is_err());
    let mut bad = m.clone();
    bad.t[0].fit.as_mut().unwrap().w_t = -1.0;
    assert!(DistFit::restore(&bad.state()).is_err());
    // A number that is not one, anywhere a fit keeps one (M5-16): it would
    // report not a number with no reason from then on.
    for spoil in 0..6 {
        let mut bad = m.clone();
        let f = bad.t[0].fit.as_mut().unwrap();
        match spoil {
            0 => f.theta[1] = f64::NAN,
            1 => f.anchor[0] = f64::INFINITY,
            2 => f.g_t[2] = f64::NAN,
            3 => f.c_t[4] = f64::NAN,
            4 => bad.t[0].kappa = f64::NAN,
            _ => bad.w_sum = f64::NAN,
        }
        assert!(DistFit::restore(&bad.state()).is_err(), "{spoil}");
    }
    assert!(DistFit::restore(&m.state()).is_ok());
}

/// The tail's Wald test from each side of its threshold, 2.7055: the
/// statistic `η² / ([I⁻¹]_ηη κ)` set at a hair under and a hair over it by
/// the Kish ratio, `[I⁻¹]_ηη` by `crate::oracle`'s LU of the `(ln s, η)`
/// block.
#[test]
fn the_tails_wald_test_is_judged_from_both_sides() {
    let theta = [0.0, 0.3, 0.2];
    let i = info_at(1.0, &theta);
    let inv = crate::oracle::solve(&[i[3], i[4], i[4], i[5]], &[0.0, 1.0])[1];
    let mut t = TFit::new();
    for (k, want) in [
        (1.0 - 1e-9, TStatus::Identified),
        (1.0 + 1e-9, TStatus::ShapeUnidentified),
    ] {
        // η² / (inv κ) = 2.7055 / k
        t.kappa = theta[2] * theta[2] / (inv * WALD_95) * k;
        assert_eq!(t.shape_status(&theta), want, "{k}");
    }
}

/// A history the decay ages under the smallest normal double is forgotten
/// whole: the next row meets a fresh fit, its start's buffer included.
#[test]
fn a_history_aged_to_nothing_restarts_the_fit() {
    let mut m = DistFit::new(cfg(20.0)).unwrap();
    for y in t_rows(300, 3, 4, 0.0, 1.0) {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.t[0].started());
    let mut fresh = DistFit::new(cfg(20.0)).unwrap();
    m.step(&[], &[Some(0.7)], 1e6, 1.0);
    fresh.step(&[], &[Some(0.7)], 0.0, 1.0);
    assert_eq!(m.t, fresh.t);
    assert_eq!(m.fit, fresh.fit);
}

/// Learn `ys` at unit weights under the half-life `hl`, keeping the index
/// of the first row the trusted sums hold (the row after their last
/// restart: a re-anchor restarts them after taking its row).
fn fit_tracking(ys: &[f64], hl: f64) -> (DistFit, usize) {
    let mut m = DistFit::new(cfg(hl)).unwrap();
    let mut first = 0;
    for (i, &y) in ys.iter().enumerate() {
        m.step(&[], &[Some(y)], 1.0, 1.0);
        if m.t[0].fit.as_ref().is_some_and(|f| f.w_t == 0.0) {
            first = i + 1;
        }
    }
    (m, first)
}

/// The trusted gradient, kept with bounded state, against the exact score
/// of the trusted rows at the fit, with and without decay, on a light tail
/// and on a heavy one whose fit moves far from the start's normal tail: each
/// coordinate within the noise of that sum, `√([W_T I]_kk)`.
#[test]
fn the_trusted_gradient_tracks_the_exact_one() {
    for (nu, hl) in [
        (4, f64::INFINITY),
        (4, 2000.0),
        (2, f64::INFINITY),
        (0, 1000.0),
    ] {
        let ys = t_rows(6_000, 31, nu, -1.0, 2.0);
        let (m, first) = fit_tracking(&ys, hl);
        let st = m.t[0].fit.as_ref().unwrap();
        let lam = Decay::Halflife(hl).factor(1.0);
        let n = ys.len();
        let rows: Vec<(f64, f64)> = (first..n)
            .map(|i| (ys[i], lam.powi((n - 1 - i) as i32)))
            .collect();
        let (g, _) = exact_gradient(&rows, &st.theta);
        let w_t: f64 = rows.iter().map(|r| r.1).sum();
        assert!(
            (w_t - st.w_t).abs() < 1e-9 * w_t,
            "nu {nu} hl {hl}: W_T {} vs {w_t}",
            st.w_t
        );
        let info = full(&info_at(st.w_t, &st.theta));
        for k in 0..3 {
            let noise = info[k][k].sqrt();
            assert!(
                (st.g_t[k] - g[k]).abs() < noise,
                "nu {nu} hl {hl}, coordinate {k}: tracked {} vs exact {} (noise {noise})",
                st.g_t[k],
                g[k]
            );
        }
    }
}

/// A fitted t state, its trusted sums replaced: the guard's two conditions
/// read from each side.
fn fitted(hl: f64) -> (DistFit, f64) {
    let ys = t_rows(4_000, 41, 4, 0.0, 1.0);
    let mut m = DistFit::new(cfg(hl)).unwrap();
    for &y in &ys {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    let w = m.fit[0].n_eff();
    (m, w)
}

#[test]
fn the_trusted_share_must_be_at_least_a_half() {
    let (m, w) = fitted(f64::INFINITY);
    let mut t = m.t[0].clone();
    let st = t.fit.as_mut().unwrap();
    st.g_t = [0.0; 3];
    st.w_t = 0.5 * w;
    assert_ne!(t.status(w, false), TStatus::NotConverged);
    let st = t.fit.as_mut().unwrap();
    st.w_t = 0.5 * w * (1.0 - 1e-12);
    assert_eq!(t.status(w, false), TStatus::NotConverged);
}

#[test]
fn the_decrement_is_read_against_the_noise_bound_from_each_side() {
    let (m, w) = fitted(2000.0);
    let mut t = m.t[0].clone();
    let w2 = t.kappa * w * w;
    let st = t.fit.as_mut().unwrap();
    st.w_t = w;
    // A gradient along the scale alone: `(W/W_T²) g² / I_ss` at the bound
    // `χ²₃(0.95) Σω²/W` (the tail is off its bound here, so `p = 3`).
    assert!(st.theta[2] > 0.0);
    let i = info_at(1.0, &st.theta);
    let inv_ss = i[5] / (i[3] * i[5] - i[4] * i[4]);
    let at = (CHI2_95[2] * w2 / w * w / inv_ss).sqrt();
    st.g_t = [0.0, at * (1.0 - 1e-9), 0.0];
    assert_ne!(t.status(w, false), TStatus::NotConverged);
    t.fit.as_mut().unwrap().g_t = [0.0, at * (1.0 + 1e-9), 0.0];
    assert_eq!(t.status(w, false), TStatus::NotConverged);
}

/// A move beyond the trust radius re-anchors: the anchor is the fit and the
/// sums restart from nothing.
#[test]
fn a_fit_that_moves_far_from_its_anchor_re_anchors_and_zeroes_the_trusted_sums() {
    // The radius from both sides: the anchor put just inside and just
    // outside 0.2 behind the fit along `ln scale`, then a row at the centre
    // of tiny weight, which barely moves the fit.
    let (m, w) = fitted(f64::INFINITY);
    let base = m.t[0].clone();
    let st = base.fit.as_ref().unwrap();
    assert!(st.w_t > 0.0);
    let i = info_at(1.0, &st.theta);
    for (r2, restarted) in [(0.19, false), (0.21, true)] {
        let mut t = base.clone();
        let s = t.fit.as_mut().unwrap();
        s.anchor = s.theta;
        s.anchor[1] -= (r2 / i[3]).sqrt();
        let y = s.theta[0];
        t.learn(y, 1e-9, w, false);
        let after = t.fit.as_ref().unwrap();
        assert_eq!(after.w_t == 0.0, restarted, "{r2}");
        if restarted {
            assert_eq!(after.anchor, after.theta, "the anchor moved to the fit");
            assert_eq!((after.g_t, after.c_t), ([0.0; 3], [0.0; 6]));
        }
    }
}

/// A row that stops short of its first-order condition keeps its own
/// score in the trusted sum: the t's density is smooth in the location,
/// so nothing replaces it. Here a row whose iteration is cut to nothing (a
/// row far out on an unequal weight, learned from a fit with no trusted
/// rows) adds `w g(y; θ)` exactly.
#[test]
fn a_rows_score_is_its_own_in_the_trusted_sum() {
    let (m, w) = fitted(f64::INFINITY);
    let mut t = m.t[0].clone();
    t.fit.as_mut().unwrap().trusted().restart(&theta(&m));
    let y = theta(&m)[0] + 2.5 * libm::exp(theta(&m)[1]);
    t.learn(y, 1.0, w, false);
    let after = t.fit.clone().unwrap();
    if after.anchor == after.theta && after.w_t == 0.0 {
        return; // re-anchored: nothing to read
    }
    let own = eval(y, &after.theta).unwrap().g;
    let d = [0, 1, 2].map(|k| after.theta[k] - theta(&m)[k]);
    // `G_T = 0 − ½(0 + 0)d + w g`: the sums were empty before the row.
    assert_eq!(after.g_t, own, "{d:?}");
}

/// Over seeds and streams the exact decrement is hard on (a Cauchy tail, a
/// regime change under decay, a tail that thickens), a fit the guard calls
/// converged is never beyond three times the noise bound by the exact
/// decrement of every learned row; the surrogate it replaced was, on the
/// Cauchy streams.
#[test]
#[ignore = "extended: the exact decrement over every row at each check"]
fn a_converged_fit_is_never_beyond_three_times_the_bound() {
    let streams: [(u32, f64, bool); 3] = [
        (1, f64::INFINITY, false),
        (4, 500.0, true),
        (1, 1000.0, false),
    ];
    for (nu, hl, regime) in streams {
        for seed in 0..3 {
            let mut r = Lcg(500 + seed);
            let n = 2_000;
            let ys: Vec<f64> = (0..n)
                .map(|i| {
                    if regime && 3 * i >= 2 * n {
                        4.0 + 8.0 * r.t(nu)
                    } else {
                        1.0 + 2.0 * r.t(nu)
                    }
                })
                .collect();
            let lam = Decay::Halflife(hl).factor(1.0);
            let mut m = DistFit::new(cfg(hl)).unwrap();
            for (i, &y) in ys.iter().enumerate() {
                m.step(&[], &[Some(y)], 1.0, 1.0);
                let k = i + 1;
                if k % 50 != 0 || m.withheld(0) == Some(DistWithheld::NotConverged) {
                    continue;
                }
                let rows: Vec<(f64, f64)> = (0..k)
                    .map(|j| (ys[j], lam.powi((k - 1 - j) as i32)))
                    .collect();
                let (dec, bound) = m.t[0].exact_decrement(&rows, false).unwrap();
                assert!(
                    dec < 3.0 * bound,
                    "nu {nu} hl {hl} seed {seed} row {k}: {dec} vs {bound}"
                );
            }
        }
    }
}

/// A tail past Cauchy's holds the fit at the tail's bound, and each row
/// that moves it a hair inside leaves the score pushing it back out. The
/// sample's maximum is then a hair away, at the bound, and the exact
/// decrement of the step to it there is under the noise; the verdict reads
/// the same step from the trusted sums, so it calls most of those fits
/// converged (57 of 63 when written). The unbounded step, which runs far
/// past the bound (the verdict before the box), called none of them
/// converged.
#[test]
fn a_tail_a_hair_inside_its_bound_and_pushed_out_is_judged_at_the_bound() {
    let hl = 500.0;
    let lam = Decay::Halflife(hl).factor(1.0);
    let (mut inside, mut judged, mut before) = (0, 0, 0);
    for seed in 0..3 {
        let mut r = Lcg(40 + seed);
        let ys: Vec<f64> = (0..3_000)
            .map(|_| {
                let u = r.u();
                let lo = 2.0 * u.min(1.0 - u);
                (u - 0.5).signum() * (1.0 / (lo * lo) - 1.0)
            })
            .collect();
        let mut m = DistFit::new(cfg(hl)).unwrap();
        for (i, &y) in ys.iter().enumerate() {
            m.step(&[], &[Some(y)], 1.0, 1.0);
            let k = i + 1;
            let Some(st) = m.t[0].fit.as_ref() else {
                continue;
            };
            if k % 25 != 0 || st.theta[2] >= ETA_MAX || st.g_t[2] <= 0.0 {
                continue;
            }
            let rows: Vec<(f64, f64)> = (0..k)
                .map(|j| (ys[j], lam.powi((k - 1 - j) as i32)))
                .collect();
            let (dec, bound) = m.t[0].exact_decrement(&rows, false).unwrap();
            let (w_sum, unit) = (m.n_eff(), info_at(1.0, &st.theta));
            if dec > bound || st.w_t < 0.5 * w_sum {
                continue;
            }
            inside += 1;
            judged += usize::from(m.withheld(0) != Some(DistWithheld::NotConverged));
            before += usize::from(trusted::converged(
                &st.g_t,
                st.w_t,
                &unit,
                w_sum,
                m.t[0].kappa,
                [true; 3],
            ));
        }
    }
    assert!(inside > 30, "{inside}");
    assert!(judged * 4 >= inside * 3, "{judged} of {inside}");
    assert_eq!(before, 0);
}

/// After the spread of a stream changes, the fit stays near the maximum of
/// the whole decayed sample, but the guard withholds it for several
/// half-lives, not one: the rows it vouches for, those learned since the
/// fit last moved far, are all of the new spread, and at the whole sample's
/// maximum their mean score is not 0 but pulls against the older rows'.
/// Read as the whole sample's, it is over the bound until the older rows
/// have decayed out of the pull. t(4) rows at a half-life of 250, the scale
/// doubled from row 2,000; at each check the guard withholds, the exact
/// decrement of every row is under a tenth of the bound, and past the
/// trusted share of a half, with every trusted row learned after the
/// change, that of the trusted rows alone is over it.
#[test]
fn a_change_of_spread_is_withheld_while_the_new_rows_pull_against_the_old() {
    let hl = 250.0;
    let lam = Decay::Halflife(hl).factor(1.0);
    for seed in [11, 12, 13] {
        let mut r = Lcg(seed);
        let ys: Vec<f64> = (0..4_000)
            .map(|i| if i < 2_000 { 1.0 } else { 2.0 } * r.t(4))
            .collect();
        let mut m = DistFit::new(DistFitCfg {
            floc: Some(0.0),
            ..cfg(hl)
        })
        .unwrap();
        let (mut first, mut last_withheld, mut checked) = (0, 0, 0);
        for (i, &y) in ys.iter().enumerate() {
            m.step(&[], &[Some(y)], 1.0, 1.0);
            let Some(st) = m.t[0].fit.as_ref() else {
                continue;
            };
            if st.w_t == 0.0 {
                first = i + 1;
            }
            let k = i + 1;
            if k == 2_000 {
                // Settled before the change: the start's wait is over.
                assert_ne!(
                    m.withheld(0),
                    Some(DistWithheld::NotConverged),
                    "seed {seed}"
                );
            }
            if k <= 2_000 || m.withheld(0) != Some(DistWithheld::NotConverged) {
                continue;
            }
            last_withheld = k;
            if k % 25 != 0 {
                continue;
            }
            let rows: Vec<(f64, f64)> = (0..k)
                .map(|j| (ys[j], lam.powi((k - 1 - j) as i32)))
                .collect();
            let (dec, bound) = m.t[0].exact_decrement(&rows, true).unwrap();
            assert!(dec < 0.1 * bound, "seed {seed} row {k}: {dec} vs {bound}");
            let w = m.fit[0].n_eff();
            if st.w_t >= 0.5 * w && first > 2_000 {
                // Once every trusted row is of the new spread (before the
                // re-anchor, the transport's own error after a drift can
                // hold the verdict too): the trusted rows' own score at the
                // fit, read as the verdict reads `G_T`, as the whole
                // weight's decrement.
                let trusted: Vec<(f64, f64)> = rows[first..].to_vec();
                let (g, _) = exact_gradient(&trusted, &st.theta);
                let scaled = g.map(|v| v * w / st.w_t);
                let (lo, hi) = bounds(&st.theta, true);
                let (t_dec, p) = trusted::exact_box_decrement(
                    &scaled,
                    &info_at(w, &st.theta),
                    &st.theta,
                    &lo,
                    &hi,
                )
                .unwrap();
                let t_bound = CHI2_95[p - 1] * m.t[0].kappa * w;
                assert!(t_dec > t_bound, "seed {seed} row {k}: {t_dec} vs {t_bound}");
                checked += 1;
            }
        }
        let span = (last_withheld - 2_000) as f64 / hl;
        eprintln!(
            "seed {seed}: withheld to {span:.2} half-lives after the change, {checked} checks past the half"
        );
        assert!(span > 1.5, "seed {seed}: {span}");
        assert!(span < 4.5, "seed {seed}: {span}");
        assert!(checked > 0, "seed {seed}");
    }
}

fn reset_info_lattice_calls() -> usize {
    INFO_LATTICE_CALLS.with(|c| {
        let prev = c.get();
        c.set(0);
        prev
    })
}

fn lattice_cfg(hl: f64, h: f64, floc: Option<f64>) -> DistFitCfg {
    DistFitCfg {
        floc,
        resolution: Some(h),
        ..cfg(hl)
    }
}

/// Under lattice `resolution`, `TState::info` caches `info_lattice(&theta, h)`
/// from the start and after every parameter move: `predict_with`, `status_lattice`,
/// zero-weight rows, and stationary rows make 0 calls to `info_lattice`; moving
/// `learn_lattice` rows make 1 call (instead of 3); and every output bit is
/// identical to recomputing `info_lattice` from scratch on every call.
#[test]
fn lattice_info_is_cached_and_matches_recomputation_to_the_bit() {
    for (h, floc) in [(2.0, None), (0.05, None), (2.0, Some(0.5))] {
        let mut r = Lcg(313);
        let ys: Vec<f64> = (0..180)
            .map(|_| {
                let raw = 0.5 + 1.5 * r.t(4);
                (raw / h).round() * h
            })
            .collect();
        let c = lattice_cfg(200.0, h, floc);
        let mut cached = DistFit::new(c.clone()).unwrap();
        let mut uncached = DistFit::new(c).unwrap();
        let mut started_checked = false;
        let mut moving_steps = 0usize;
        for (i, &y) in ys.iter().enumerate() {
            // Force `uncached` to recompute `info_lattice` in both `status_lattice`
            // and `learn_lattice` (the pre-PLAN-690 behavior).
            if let Some(st) = uncached.t[0].fit.as_mut() {
                st.info = None;
            }
            let was_started = cached.t[0].started();
            // `predict_with` / `status_lattice` on a started cached model must make 0 calls.
            reset_info_lattice_calls();
            let p_cached = cached.predict_with(&[], &[Some(y)], 1.0);
            let predict_calls = reset_info_lattice_calls();
            let p_uncached = uncached.predict_with(&[], &[Some(y)], 1.0);
            assert_eq!(
                bits(&p_cached),
                bits(&p_uncached),
                "h={h} floc={floc:?} row {i} predict"
            );
            if was_started {
                assert_eq!(predict_calls, 0, "h={h} floc={floc:?} row {i} predict");
            }

            let w = if i % 19 == 18 { 0.0 } else { 1.0 };
            let theta_before = cached.t[0].theta();
            reset_info_lattice_calls();
            let s_cached = cached.step(&[], &[Some(y)], 1.0, w);
            let step_calls = reset_info_lattice_calls();
            let s_uncached = uncached.step(&[], &[Some(y)], 1.0, w);
            assert_eq!(
                bits(&s_cached),
                bits(&s_uncached),
                "h={h} floc={floc:?} row {i} step"
            );
            assert_eq!(cached.t[0].theta(), uncached.t[0].theta());

            if !was_started && cached.t[0].started() {
                // Immediately after `try_start_lattice`, the cache is already populated.
                let st = cached.t[0].fit.as_ref().unwrap();
                let fresh = info_lattice(&st.theta, h);
                assert_eq!(st.info, fresh, "h={h} floc={floc:?} right after start");
                assert!(st.info.is_some());
                started_checked = true;
            } else if was_started {
                let st = cached.t[0].fit.as_ref().unwrap();
                if w == 0.0 {
                    assert_eq!(step_calls, 0, "zero-weight row must not call info_lattice");
                } else if theta_before != Some(st.theta) {
                    assert_eq!(
                        step_calls, 1,
                        "moving row must call info_lattice once (only for i_new)"
                    );
                    moving_steps += 1;
                } else {
                    assert_eq!(
                        step_calls, 0,
                        "stationary row must not recompute info_lattice"
                    );
                }
                let fresh = info_lattice(&st.theta, h);
                assert_eq!(
                    st.info.map(|a| a.map(f64::to_bits)),
                    fresh.map(|a| a.map(f64::to_bits)),
                    "h={h} floc={floc:?} row {i} cached info vs fresh"
                );
            }
        }
        assert!(started_checked, "h={h} floc={floc:?} never started");
        assert!(
            moving_steps > 20,
            "h={h} floc={floc:?} moving={moving_steps}"
        );

        // Explicit stationary row (`!any_moved`): a tiny weight at the current
        // location with zero score along `loc` and step below `1e-15 * w` or no
        // ascent leaves `theta` untouched and makes 0 calls to `info_lattice`.
        let mut stat_cached = cached.clone();
        let mut stat_uncached = cached.clone();
        stat_uncached.t[0].fit.as_mut().unwrap().info = None;
        let th_before = stat_cached.t[0].theta().unwrap();
        reset_info_lattice_calls();
        // Weight tiny enough relative to `w_before` that `0.5 * dec <= 1e-15 * w`.
        let s1 = stat_cached.step(&[], &[Some(th_before[0])], 1.0, 1e-20);
        let stat_calls = reset_info_lattice_calls();
        let s2 = stat_uncached.step(&[], &[Some(th_before[0])], 1.0, 1e-20);
        assert_eq!(stat_cached.t[0].theta(), Some(th_before));
        assert_eq!(stat_calls, 0, "h={h} floc={floc:?} stationary step");
        assert_eq!(bits(&s1), bits(&s2));
        assert_eq!(stat_cached.t[0].fit, stat_uncached.t[0].fit);
    }
}

/// Save/restore mid-stream under lattice `resolution` matches an uninterrupted
/// run to the bit; a state saved without `info` (pre-cache schema 73) loads,
/// predicts to the bit via fallback, and repopulates `info` on the next learned
/// row; continuous `t` leaves `info` absent from serialized msgpack bytes.
#[test]
fn lattice_info_cache_survives_save_load_chunks_and_legacy_none_state() {
    let h = 2.0;
    for floc in [None, Some(0.5)] {
        let mut r = Lcg(419);
        let ys: Vec<f64> = (0..180)
            .map(|_| ((0.5 + 1.5 * r.t(4)) / h).round() * h)
            .collect();
        let c = lattice_cfg(200.0, h, floc);
        let mut whole = DistFit::new(c.clone()).unwrap();
        let mut first_started = None;
        let want: Vec<Step> = ys
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                let s = whole.step(&[], &[Some(y)], 1.0, 1.0);
                if first_started.is_none() && whole.t[0].started() {
                    first_started = Some(i + 1);
                }
                s
            })
            .collect();
        let start_cut = first_started.expect("lattice t started");

        for cut in [5, start_cut, start_cut + 40] {
            let mut m = DistFit::new(c.clone()).unwrap();
            let mut got: Vec<Step> = ys[..cut]
                .iter()
                .map(|&y| m.step(&[], &[Some(y)], 1.0, 1.0))
                .collect();
            let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
            let restored_state: State = rmp_serde::from_slice(&bytes).unwrap();
            let mut resumed = DistFit::restore(&restored_state).unwrap();
            assert_eq!(rmp_serde::to_vec_named(&resumed.state()).unwrap(), bytes);
            got.extend(
                ys[cut..]
                    .iter()
                    .map(|&y| resumed.step(&[], &[Some(y)], 1.0, 1.0)),
            );
            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                assert_eq!(bits(a), bits(b), "floc={floc:?} cut={cut} row={i}");
            }
            assert_eq!(resumed, whole);
        }

        // Legacy state lacking cached `info` (`info: None`) under `resolution = Some(h)`.
        let cut = start_cut + 40;
        let mut legacy = DistFit::new(c.clone()).unwrap();
        for &y in &ys[..cut] {
            legacy.step(&[], &[Some(y)], 1.0, 1.0);
        }
        legacy.t[0].fit.as_mut().unwrap().info = None;
        let legacy_bytes = rmp_serde::to_vec_named(&legacy.state()).unwrap();
        let legacy_val = rmpv::decode::read_value(&mut legacy_bytes.as_slice()).unwrap();
        assert!(
            !format!("{legacy_val:?}").contains("\"info\""),
            "None info must be skipped in msgpack"
        );
        let state: State = rmp_serde::from_slice(&legacy_bytes).unwrap();
        let mut resumed = DistFit::restore(&state).unwrap();
        assert!(resumed.t[0].fit.as_ref().unwrap().info.is_none());
        // `predict_with` falls back to `info_lattice` and matches bit-for-bit.
        reset_info_lattice_calls();
        let p_legacy = resumed.predict_with(&[], &[Some(ys[cut])], 1.0);
        assert_eq!(reset_info_lattice_calls(), 1);
        assert_eq!(bits(&p_legacy), bits(&want[cut]));
        // Learning the next row populates `st.info`, and the rest matches bit-for-bit.
        let s_first = resumed.step(&[], &[Some(ys[cut])], 1.0, 1.0);
        assert_eq!(bits(&s_first), bits(&want[cut]));
        assert!(resumed.t[0].fit.as_ref().unwrap().info.is_some());
        for (i, &y) in ys[cut + 1..].iter().enumerate() {
            let s = resumed.step(&[], &[Some(y)], 1.0, 1.0);
            assert_eq!(bits(&s), bits(&want[cut + 1 + i]));
        }
        assert_eq!(resumed, whole);
    }

    // Continuous `t` (`resolution: None`) keeps `info: None` and omits it on wire.
    let (cont, _) = fitted(200.0);
    assert!(cont.t[0].fit.as_ref().unwrap().info.is_none());
    let cont_bytes = rmp_serde::to_vec_named(&cont.state()).unwrap();
    let cont_val = rmpv::decode::read_value(&mut cont_bytes.as_slice()).unwrap();
    assert!(!format!("{cont_val:?}").contains("\"info\""));
}

/// Crossing the coarse/fine lattice threshold (`h / scale == 0.15`) in both
/// directions updates `TState::info` cleanly to match fresh `info_lattice`
/// bit-for-bit on every row.
#[test]
fn lattice_info_cache_tracks_coarse_fine_scale_transitions() {
    let h = 2.0;
    let thresh_scale = h / lattice::FINE_RATIO; // ~13.333
    let mut r = Lcg(521);
    let mut ys = Vec::with_capacity(420);
    // Phase 1: coarse (scale ~ 1.0 < 13.33)
    for _ in 0..100 {
        ys.push(((1.0 * r.t(4)) / h).round() * h);
    }
    // Phase 2: fine (scale ~ 40.0 > 13.33)
    for _ in 0..160 {
        ys.push(((40.0 * r.t(4)) / h).round() * h);
    }
    // Phase 3: back to coarse (scale ~ 1.0 < 13.33)
    for _ in 0..160 {
        ys.push(((1.0 * r.t(4)) / h).round() * h);
    }
    let c = lattice_cfg(30.0, h, None);
    let mut cached = DistFit::new(c.clone()).unwrap();
    let mut uncached = DistFit::new(c).unwrap();
    let (mut saw_coarse_1, mut saw_fine, mut saw_coarse_2) = (false, false, false);
    for (i, &y) in ys.iter().enumerate() {
        if let Some(st) = uncached.t[0].fit.as_mut() {
            st.info = None;
        }
        let s1 = cached.step(&[], &[Some(y)], 1.0, 1.0);
        let s2 = uncached.step(&[], &[Some(y)], 1.0, 1.0);
        assert_eq!(bits(&s1), bits(&s2), "row {i}");
        if let Some(st) = cached.t[0].fit.as_ref() {
            let scale = libm::exp(st.theta[1]);
            if scale < thresh_scale {
                if saw_fine {
                    saw_coarse_2 = true;
                } else {
                    saw_coarse_1 = true;
                }
            } else if saw_coarse_1 {
                saw_fine = true;
            }
            let fresh = info_lattice(&st.theta, h).unwrap();
            assert_eq!(
                st.info.unwrap().map(f64::to_bits),
                fresh.map(f64::to_bits),
                "row {i} scale={scale}"
            );
        }
    }
    assert!(
        saw_coarse_1 && saw_fine && saw_coarse_2,
        "transitions: coarse1={saw_coarse_1} fine={saw_fine} coarse2={saw_coarse_2}"
    );
}

/// `DistFit::restore` refuses a continuous `t` state carrying a cached lattice
/// `info`, and refuses any lattice `t` state with non-finite entries or
/// negative diagonals in `info`; zero diagonals remain legal and degrade safely.
#[test]
fn lattice_info_validation_refuses_corrupt_or_misplaced_cache() {
    // Continuous `t` with misplaced `info: Some(...)` is refused.
    let (cont, _) = fitted(200.0);
    let mut bad = cont.clone();
    bad.t[0].fit.as_mut().unwrap().info = Some([1.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
    assert!(DistFit::restore(&bad.state()).is_err());

    // Build a started lattice `t` state.
    let h = 2.0;
    let mut r = Lcg(617);
    let mut m = DistFit::new(lattice_cfg(200.0, h, None)).unwrap();
    for _ in 0..80 {
        let y = ((0.5 + 1.5 * r.t(4)) / h).round() * h;
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.t[0].started());
    assert!(DistFit::restore(&m.state()).is_ok());

    // Non-finite entry in any of the 6 packed slots is refused.
    for slot in 0..6 {
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut spoiled = m.clone();
            spoiled.t[0].fit.as_mut().unwrap().info.as_mut().unwrap()[slot] = bad_val;
            assert!(
                DistFit::restore(&spoiled.state()).is_err(),
                "slot {slot} val {bad_val}"
            );
        }
    }
    // Negative diagonal entry (`0`, `3`, `5`) is refused.
    for diag in [0, 3, 5] {
        let mut spoiled = m.clone();
        spoiled.t[0].fit.as_mut().unwrap().info.as_mut().unwrap()[diag] = -1e-6;
        assert!(DistFit::restore(&spoiled.state()).is_err(), "diag {diag}");
    }
    // Zero diagonals are accepted by `sound()` and withhold cleanly as `NotConverged`.
    let mut zeroed = m.clone();
    zeroed.t[0].fit.as_mut().unwrap().info = Some([0.0; 6]);
    let restored = DistFit::restore(&zeroed.state()).unwrap();
    assert_eq!(restored.withheld(0), Some(DistWithheld::NotConverged));
}

/// Aging a lattice `t` fit past `f64::MIN_POSITIVE` drops its `TState` and
/// cached `info` cleanly so the restarted fit matches a fresh model to the bit.
#[test]
fn lattice_history_aged_to_nothing_clears_cached_info() {
    let h = 2.0;
    let c = lattice_cfg(20.0, h, None);
    let mut r = Lcg(733);
    let mut m = DistFit::new(c.clone()).unwrap();
    for _ in 0..100 {
        let y = ((1.5 * r.t(4)) / h).round() * h;
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.t[0].fit.as_ref().is_some_and(|f| f.info.is_some()));
    let mut fresh = DistFit::new(c).unwrap();
    m.step(&[], &[Some(2.0)], 1e6, 1.0);
    fresh.step(&[], &[Some(2.0)], 0.0, 1.0);
    assert_eq!(m.t, fresh.t);
    assert_eq!(m.fit, fresh.fit);
}
