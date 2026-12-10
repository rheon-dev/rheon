use super::*;
use crate::Decay;
use crate::dist_fit::{DistFamily, DistFit, DistFitCfg, DistWithheld};
use crate::model::{OnlineModel, State, Step};

fn cfg(half_life: f64) -> DistFitCfg {
    DistFitCfg {
        n_targets: 1,
        family: DistFamily::SkewT,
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
    /// Hansen's skewed t of integer `nu` degrees of freedom (0: the normal's
    /// tail) and skew `lam`, mean 0 and variance 1: the t of variance 1,
    /// its magnitude scaled by `1 − λ` on the left, with probability
    /// `(1 − λ)/2`, and by `1 + λ` on the right, less its mean `a`, over its
    /// standard deviation `b`.
    fn skewt(&mut self, nu: u32, lam: f64) -> f64 {
        let mut t = self.normal();
        if nu > 0 {
            let chi: f64 = (0..nu).map(|_| self.normal().powi(2)).sum();
            t /= (chi / f64::from(nu - 2)).sqrt();
        }
        let x = if self.u() < 0.5 * (1.0 - lam) {
            -(1.0 - lam) * t.abs()
        } else {
            (1.0 + lam) * t.abs()
        };
        let eta = if nu == 0 { 0.0 } else { 1.0 / f64::from(nu) };
        let sh = Shape::new(eta, lam);
        (x - sh.a) / sh.b
    }
}

fn rows(n: usize, seed: u64, nu: u32, lam: f64, loc: f64, scale: f64) -> Vec<f64> {
    let mut r = Lcg(seed);
    (0..n).map(|_| loc + scale * r.skewt(nu, lam)).collect()
}

fn bits(s: &Step) -> Vec<u64> {
    s.pred.iter().map(|v| v.to_bits()).collect()
}

fn theta(m: &DistFit) -> [f64; 4] {
    m.skewt[0].theta().unwrap()
}

/// The exact gradient of the whole weighted log likelihood at `θ`, its
/// information `Σ ω I`, and `(Σω, Σω²)`, over `ys` at unit weights and the
/// decay `lam` a row.
fn exact(ys: &[f64], lam: f64, th: &[f64; 4]) -> ([f64; 4], [f64; 10], f64, f64) {
    let n = ys.len();
    let mut g = [0.0; 4];
    let mut h = [0.0; 10];
    let (mut w, mut w2) = (0.0, 0.0);
    for (i, &y) in ys.iter().enumerate() {
        let om = lam.powi((n - 1 - i) as i32);
        let e = eval(y, th).unwrap();
        for (gk, ek) in g.iter_mut().zip(&e.g) {
            *gk += om * ek;
        }
        for (hk, ek) in h.iter_mut().zip(&e.exp) {
            *hk += om * ek;
        }
        w += om;
        w2 += om * om;
    }
    (g, h, w, w2)
}

/// The exact decrement at the fit and the noise scale `Σω²/Σω`.
fn exact_decrement(ys: &[f64], lam: f64, th: &[f64; 4], free: [bool; 4]) -> (f64, f64) {
    let (g, h, w, w2) = exact(ys, lam, th);
    let step = chol_solve(&full(&h), &g, free).unwrap();
    (dot(&step, &g), w2 / w)
}

/// A long skewed-t stream: the fit near the truth, its shape identified,
/// and the fit a stationary point of the whole weighted likelihood to
/// within a small part of the noise.
#[test]
fn a_long_skewed_stream_is_fitted_near_the_truth_and_the_maximum() {
    let hl = 3000.0;
    for (seed, nu, lam) in [(21, 5, -0.3), (22, 8, 0.5)] {
        let ys = rows(30_000, seed, nu, lam, 2.0, 0.5);
        let mut m = DistFit::new(cfg(hl)).unwrap();
        for &y in &ys {
            m.step(&[], &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(m.withheld(0), None);
        let (loc, scale) = m.params(0);
        let df = m.df(0).unwrap();
        let l = m.lambda(0).unwrap();
        assert!((loc - 2.0).abs() < 0.03, "{loc}");
        assert!((scale - 0.5).abs() < 0.03, "{scale}");
        assert!((df - f64::from(nu)).abs() < 0.3 * f64::from(nu), "{df}");
        assert!((l - lam).abs() < 0.06, "{l}");
        let lam_d = Decay::Halflife(hl).factor(1.0);
        let (dec, noise) = exact_decrement(&ys, lam_d, &theta(&m), [true; 4]);
        // Measured 0.0059 and 0.018 against a noise bound of 4.7: held at a
        // twentieth of the bound.
        assert!(dec < 0.05 * noise * CHI2_95[3], "{seed}: {dec}");
    }
}

/// Normal data: the shape is seldom told from the normal's, and while it
/// is not, `loc` and `scale` report and nothing that reads the shape does.
#[test]
fn a_normal_stream_leaves_the_shape_unidentified() {
    let (mut identified, mut waited) = (0, 0);
    for seed in 0..20 {
        let ys = rows(3000, 100 + seed, 0, 0.0, 1.0, 2.0);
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
                // The guard may wait on a fit inside its bound (after a
                // re-anchor, until the rows learned since hold half the
                // weight); it is never far from the maximum.
                let th = theta(&m);
                let lam = Decay::Halflife(1000.0).factor(1.0);
                let (d, n) = exact_decrement(&ys, lam, &th, [true; 4]);
                assert!(
                    other == Some(DistWithheld::NotConverged) && d < CHI2_95[3] * n,
                    "{seed}: {other:?} theta {th:?} exact dec {d} noise {n}"
                );
                waited += 1;
            }
        }
        let (loc, scale) = m.params(0);
        assert!(
            (loc - 1.0).abs() < 0.2 && (scale - 2.0).abs() < 0.2,
            "{loc} {scale}"
        );
    }
    assert!(identified <= 4, "{identified} of 20");
    assert!(waited <= 2, "{waited} of 20");
}

/// The standard errors of `ln σ` and of `λ` at the fit `th` over `ys`
/// (unit weights, decay `lam`), by `crate::oracle`'s LU on the expected
/// information over every free coordinate (a coordinate at a bound its
/// score pushes out of held), at the rows' Kish ratio.
fn start_ses(ys: &[f64], lam: f64, th: &[f64; 4]) -> [f64; 2] {
    let (g, h, w, w2) = exact(ys, lam, th);
    let kappa = w2 / (w * w);
    let free = free_at(th, &g, false);
    let keep: Vec<usize> = (0..4).filter(|&k| free[k]).collect();
    let hf = full(&h);
    let m: Vec<f64> = keep
        .iter()
        .flat_map(|&i| keep.iter().map(move |&j| hf[i][j] / w))
        .collect();
    let v = 1.0 - 2.0 * th[2];
    [[0.0, 1.0, 1.0 / v, 0.0], [0.0, 0.0, 0.0, 1.0]].map(|a| {
        let e: Vec<f64> = keep.iter().map(|&k| a[k]).collect();
        let x = crate::oracle::solve(&m, &e);
        (e.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>() * kappa).sqrt()
    })
}

/// Before the start every slot is withheld with its reason. The start is
/// the maximum of the buffered rows' weighted likelihood, taken on the first
/// row at which its own information pins `ln σ` and `λ` to standard errors
/// of 1/4: a stationary point of the rows learned there, both errors at
/// most 1/4, and the maximum the row before it not yet pinned.
#[test]
fn the_start_waits_for_a_variance_and_its_precision() {
    let mut m = DistFit::new(cfg(f64::INFINITY)).unwrap();
    assert_eq!(m.withheld(0), Some(DistWithheld::NoWeight));
    let ys = rows(400, 3, 6, 0.2, 1.0, 1.0);
    let mut n = 0;
    let mut before = m.skewt[0].clone();
    while !m.skewt[0].started() {
        before = m.skewt[0].clone();
        let s = m.step(&[], &[Some(ys[n])], 1.0, 1.0);
        n += 1;
        if !m.skewt[0].started() {
            assert!(s.pred.iter().all(|v| v.is_nan()));
            assert_ne!(m.withheld(0), None, "{n}");
        }
    }
    let th = theta(&m);
    let (g, h, _, _) = exact(&ys[..n], 1.0, &th);
    let step = chol_solve(&full(&h), &g, free_at(&th, &g, false)).unwrap();
    // at its maximum: the gain under 10⁻⁶ nats at the Kish count
    assert!(0.5 * dot(&step, &g) <= 1e-6, "{}", dot(&step, &g));
    assert!(start_ses(&ys[..n], 1.0, &th).iter().all(|e| *e <= 0.25));
    let mut b = before.start.clone();
    assert!(b.fit(&SkewTLikelihood, None).is_none());
    // the row before, a standard error over 1/4 or the start's 95% region
    // past the trust radius
    if b.cand.len() == 4 {
        let th0: [f64; 4] = std::array::from_fn(|k| b.cand[k]);
        let ses = start_ses(&ys[..n - 1], 1.0, &th0);
        let (g0, _, _, _) = exact(&ys[..n - 1], 1.0, &th0);
        let p = free_at(&th0, &g0, false).iter().filter(|f| **f).count();
        let wide = CHI2_95[p - 1] / (n - 1) as f64 > crate::dist_fit::trusted::TRUST_RADIUS2;
        assert!(ses.iter().any(|e| *e > 0.25) || wide, "{ses:?}");
    }
    assert_eq!(m.skewt[0].start, Start::default());
}

fn cfg2(floc: Option<f64>) -> DistFitCfg {
    DistFitCfg {
        n_targets: 2,
        floc,
        ..cfg(60.0)
    }
}

/// Two targets of skewed t draws, irregular clock deltas, unequal weights,
/// a few rows of weight 0, the second target absent on every fifth row.
fn stream(n: usize, seed: u64) -> Vec<(Vec<Option<f64>>, f64, f64)> {
    let mut r = Lcg(seed);
    (0..n)
        .map(|i| {
            let y = vec![
                Some(1.0 + 0.5 * r.skewt(4, -0.6)),
                (i % 5 != 4).then(|| -2.0 + 3.0 * r.skewt(3, 0.5)),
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
            let params: Vec<_> = (0..2)
                .map(|j| (m.params(j), m.df(j), m.lambda(j)))
                .collect();
            let shapes: Vec<_> = (0..2)
                .map(|j| m.skewt[j].theta().map(|t| (t[2], t[3])))
                .collect();
            let s = m.step(&[], &y, d, w);
            assert_eq!(bits(&before), bits(&s));
            for (j, slots) in s.pred.chunks(c.slots()).enumerate() {
                match reasons[j] {
                    None => {
                        seen[0] += 1;
                        let ((loc, scale), df, l) =
                            (params[j].0, params[j].1.unwrap(), params[j].2.unwrap());
                        let (eta, lam) = shapes[j].unwrap();
                        assert_eq!(slots[..4], [loc, scale, df, l]);
                        assert_eq!((df, l), (1.0 / eta, lam));
                        if let Some(f) = floc {
                            assert_eq!(loc, f);
                        }
                        let sh = Shape::new(eta, lam);
                        for (k, p) in c.quantiles.iter().enumerate() {
                            let want = loc + scale * sh.ppf(*p);
                            assert_eq!(slots[4 + k].to_bits(), want.to_bits());
                        }
                        let es = loc + scale * sh.lower_es(0.05);
                        assert_eq!(slots[7].to_bits(), es.to_bits());
                        if let Some(v) = y[j] {
                            let z = (v - loc) / scale;
                            assert_eq!(slots[8], sh.cdf(z));
                            let ls = sh.log_density(z) - scale.ln();
                            assert!((slots[9] - ls).abs() < 1e-14 * ls.abs().max(1.0));
                        } else {
                            assert!(slots[8].is_nan() && slots[9].is_nan());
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
        // A reported fit and a withheld one each read on several rows (from
        // its maximum's start the skew is told from the normal's as soon as
        // the fit reports).
        assert!(seen[0] > 5 && seen[2] > 5, "{floc:?}: {seen:?}");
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
            assert_eq!(a.skewt[j].theta(), m.skewt[j].theta());
            assert_eq!(a.skewt[j].kappa.to_bits(), m.skewt[j].kappa.to_bits());
            let mut aged = m.skewt[j].start.clone();
            aged.decay(lam);
            assert_eq!(a.skewt[j].start, aged);
            if let (Some(x), Some(y)) = (&a.skewt[j].fit, &m.skewt[j].fit) {
                assert_eq!(x.anchor, y.anchor);
                assert_eq!(x.w_t.to_bits(), (y.w_t * lam).to_bits());
                assert_eq!(x.g_t, y.g_t.map(|v| v * lam));
            }
        }
        assert_eq!(a.n_eff(), m.n_eff() * lam);
    }
}

/// A constant target is a variance of 0: withheld, never divided by, and
/// the fit never started on it.
#[test]
fn a_constant_target_is_withheld_not_divided_by() {
    let mut m = DistFit::new(cfg(30.0)).unwrap();
    for _ in 0..200 {
        let s = m.step(&[], &[Some(0.25)], 1.0, 1.0);
        assert!(s.pred.iter().all(|v| v.is_nan()));
    }
    assert_eq!(m.withheld(0), Some(DistWithheld::DegenerateVariance));
    assert!(!m.skewt[0].started());
}

/// A fixed location stays where it is set, and the scale and shape are
/// fitted about it: the mean of a skewed stream is its `floc`.
#[test]
fn a_fixed_location_is_held() {
    let ys = rows(20_000, 8, 6, -0.4, 0.0, 1.5);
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
    assert!((m.df(0).unwrap() - 6.0).abs() < 2.0, "{:?}", m.df(0));
    assert!(
        (m.lambda(0).unwrap() + 0.4).abs() < 0.08,
        "{:?}",
        m.lambda(0)
    );
    assert_eq!(m.withheld(0), None);
}

/// A saved state whose sums are missing, present under another family, or
/// whose shape is out of its bounds, is refused.
#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let mut m = DistFit::new(cfg2(None)).unwrap();
    for (y, d, w) in stream(400, 6) {
        m.step(&[], &y, d, w);
    }
    assert!(m.skewt[0].started());
    let mut bad = m.clone();
    bad.skewt.pop();
    assert!(DistFit::restore(&bad.state()).is_err());
    for family in [DistFamily::Normal, DistFamily::StudentT] {
        let mut bad = m.clone();
        bad.cfg.family = family;
        assert!(DistFit::restore(&bad.state()).is_err());
    }
    for (k, v) in [(2, -0.1), (2, 0.6), (3, 1.0), (3, -1.2)] {
        let mut bad = m.clone();
        bad.skewt[0].fit.as_mut().unwrap().theta[k] = v;
        assert!(DistFit::restore(&bad.state()).is_err(), "{k} {v}");
    }
    let mut bad = m.clone();
    bad.skewt[0].fit.as_mut().unwrap().w_t = -1.0;
    assert!(DistFit::restore(&bad.state()).is_err());
    assert!(DistFit::restore(&m.state()).is_ok());
}

/// Learn `ys` at unit weights under the half-life `hl`, keeping the index
/// of the first row the trusted sums hold (the row after their last
/// restart).
fn fit_tracking(ys: &[f64], hl: f64) -> (DistFit, usize) {
    let mut m = DistFit::new(cfg(hl)).unwrap();
    let mut first = 0;
    for (i, &y) in ys.iter().enumerate() {
        m.step(&[], &[Some(y)], 1.0, 1.0);
        if m.skewt[0].fit.as_ref().is_some_and(|f| f.w_t == 0.0) {
            first = i + 1;
        }
    }
    (m, first)
}

/// The trusted gradient, kept with bounded state, against the exact score
/// of the trusted rows at the fit, with and without decay, skewed and
/// heavy: each coordinate within the noise of that sum, `√([W_T I]_kk)`.
#[test]
fn the_trusted_gradient_tracks_the_exact_one() {
    for (nu, lam, hl) in [
        (5, 0.3, 2000.0),
        (5, 0.3, f64::INFINITY),
        (3, -0.5, f64::INFINITY),
    ] {
        let ys = rows(6_000, 31, nu, lam, -1.0, 2.0);
        let (m, first) = fit_tracking(&ys, hl);
        let st = m.skewt[0].fit.as_ref().unwrap();
        let ys = &ys[first..];
        let decay = Decay::Halflife(hl).factor(1.0);
        let (g, _, w_t, _) = exact(ys, decay, &st.theta);
        assert!((w_t - st.w_t).abs() < 1e-9 * w_t, "W_T {} vs {w_t}", st.w_t);
        let info = full(&info_at(st.w_t, &st.theta));
        for k in 0..4 {
            let noise = info[k][k].sqrt();
            assert!(
                (st.g_t[k] - g[k]).abs() < noise,
                "nu {nu} lam {lam} hl {hl}, coordinate {k}: tracked {} vs exact {} (noise {noise})",
                st.g_t[k],
                g[k]
            );
        }
    }
}

fn fitted(hl: f64) -> (DistFit, f64) {
    let ys = rows(4_000, 41, 6, 0.3, 0.0, 1.0);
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
    let mut t = m.skewt[0].clone();
    let st = t.fit.as_mut().unwrap();
    st.g_t = [0.0; 4];
    st.w_t = 0.5 * w;
    assert_ne!(t.status(w, false), TStatus::NotConverged);
    t.fit.as_mut().unwrap().w_t = 0.5 * w * (1.0 - 1e-12);
    assert_eq!(t.status(w, false), TStatus::NotConverged);
}

#[test]
fn the_decrement_is_read_against_the_noise_bound_from_each_side() {
    let (m, w) = fitted(2000.0);
    let mut t = m.skewt[0].clone();
    let w2 = t.kappa * w * w;
    let st = t.fit.as_mut().unwrap();
    st.w_t = w;
    assert_eq!(free_at(&st.theta, &[0.0; 4], false), [true; 4]);
    // A gradient along `I e_1`, the scale's column: its statistic is
    // `(W/W_T²) e_1ᵀ I e_1 c²` with `c` its multiple.
    let i = full(&info_at(1.0, &st.theta));
    let dir = i[1];
    let unit = dot(&dir, &chol_solve(&i, &dir, [true; 4]).unwrap());
    let at = (CHI2_95[3] * w2 / w * w / unit).sqrt();
    st.g_t = dir.map(|v| v * at * (1.0 - 1e-9));
    assert_ne!(t.status(w, false), TStatus::NotConverged);
    t.fit.as_mut().unwrap().g_t = dir.map(|v| v * at * (1.0 + 1e-9));
    assert_eq!(t.status(w, false), TStatus::NotConverged);
}

#[test]
fn a_fit_that_moves_far_from_its_anchor_re_anchors_and_zeroes_the_trusted_sums() {
    let (mut m, _) = fitted(f64::INFINITY);
    let before = m.skewt[0].fit.clone().unwrap();
    assert!(before.w_t > 0.0);
    m.step(&[], &[Some(200.0)], 1.0, 1e3);
    let after = m.skewt[0].fit.clone().unwrap();
    assert_ne!(after.theta, before.theta);
    assert_eq!(after.anchor, after.theta, "the anchor moved to the fit");
    assert_eq!(
        (after.w_t, after.g_t, after.c_t),
        (0.0, [0.0; 4], [0.0; 10])
    );
    assert_eq!(m.withheld(0), Some(DistWithheld::NotConverged));
}

/// Over seeds and streams the exact decrement is hard on (a tail past the
/// family's bound, a regime change under decay), a fit the guard calls
/// converged is never beyond three times the noise bound by the exact
/// decrement of every learned row.
#[test]
#[ignore = "extended: the exact decrement over every row at each check"]
fn a_converged_fit_is_never_beyond_three_times_the_bound() {
    for (nu, hl, regime) in [(1, f64::INFINITY, false), (4, 500.0, true)] {
        for seed in 0..3 {
            let mut r = Lcg(500 + seed);
            let n = 2_000;
            let ys: Vec<f64> = (0..n)
                .map(|i| {
                    // Cauchy draws for `nu = 1`, past the family's `df > 2`.
                    let z = if nu == 1 {
                        r.normal() / r.normal()
                    } else {
                        r.skewt(nu, 0.3)
                    };
                    if regime && 3 * i >= 2 * n {
                        4.0 + 8.0 * z
                    } else {
                        1.0 + 2.0 * z
                    }
                })
                .collect();
            let decay = Decay::Halflife(hl).factor(1.0);
            let mut m = DistFit::new(cfg(hl)).unwrap();
            for (i, &y) in ys.iter().enumerate() {
                m.step(&[], &[Some(y)], 1.0, 1.0);
                let k = i + 1;
                if k % 50 != 0 || m.withheld(0) == Some(DistWithheld::NotConverged) {
                    continue;
                }
                let rows: Vec<(f64, f64)> = (0..k)
                    .map(|j| (ys[j], decay.powi((k - 1 - j) as i32)))
                    .collect();
                let (dec, bound) = m.skewt[0].exact_decrement(&rows, false).unwrap();
                assert!(
                    dec < 3.0 * bound,
                    "nu {nu} hl {hl} seed {seed} row {k}: {dec} vs {bound}"
                );
            }
        }
    }
}

/// One row far out moves the shape no further than the whole likelihood
/// says: the fit stays near the maximum after it (the exact decrement
/// measured 0.61 and 2.1 against a bound of 9.5).
#[test]
fn an_outlier_moves_the_shape_no_further_than_the_likelihood() {
    let mut ys = rows(2000, 5, 0, 0.0, 0.0, 1.0);
    let mut m = DistFit::new(cfg(f64::INFINITY)).unwrap();
    for &y in &ys {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    for out in [8.0, -30.0] {
        m.step(&[], &[Some(out)], 1.0, 1.0);
        ys.push(out);
        let th = theta(&m);
        let free = free_at(&th, &exact(&ys, 1.0, &th).0, false);
        let (dec, noise) = exact_decrement(&ys, 1.0, &th, free);
        assert!(th[2] < 0.3, "{out}: {th:?}");
        assert!(dec < noise * CHI2_95[3], "{out}: {dec}");
    }
}

/// Near `ν = 2` the standard deviation and the tail are nearly the same
/// direction of the likelihood (the information's `(ln σ, η)` block has a
/// determinant three parts in ten thousand of its diagonal's product at
/// `ν = 2.05`), so a row at the centre once moved `ln σ` by −20 in that
/// direction for almost nothing; the fit steps the kernel's scale `ln s`
/// instead, in which the block is the t's. A heavy, skewed stream of 4
/// degrees of freedom keeps its scale and converges.
#[test]
fn a_heavy_tail_does_not_collapse_the_scale() {
    for seed in 0..8 {
        let ys = rows(800, 300 + seed, 4, -0.5, 3.0, 1.0);
        let mut m = DistFit::new(cfg(300.0)).unwrap();
        let mut not_converged = 0;
        for &y in &ys {
            m.step(&[], &[Some(y)], 1.0, 1.0);
            if m.withheld(0) == Some(DistWithheld::NotConverged) {
                not_converged += 1;
            }
        }
        let (loc, scale) = m.params(0);
        assert!(
            (loc - 3.0).abs() < 0.2 && (scale - 1.0).abs() < 0.25,
            "{seed}: {loc} {scale}"
        );
        // Measured 75 to 235 rows on seven streams, the start's buffer
        // included, and 700 on the fifth, where the trusted sums read the
        // fit as over its bound while the exact decrement was at a third to
        // a half of it (rows 150 to 700): the guard's caution, not the fit's
        // error. Since the skew's edge is no start (review 584 B3c): 90 to
        // 323 on seven, 382 on the sixth.
        assert!(not_converged < 720, "{seed}: {not_converged}");
        assert_eq!(m.withheld(0), None, "{seed}");
    }
}

/// The shape's joint Wald test from each side of its threshold, 5.1384: the
/// statistic `sᵀ V⁻¹ s` set a hair under and over it by the Kish ratio, `V`
/// the `(η, λ)` block of `I⁻¹` by `crate::oracle`'s LU.
#[test]
fn the_shapes_wald_test_is_judged_from_both_sides() {
    let theta = [0.0, 0.1, 0.15, 0.3];
    let i = full(&info_at(1.0, &theta));
    let flat: Vec<f64> = i.iter().flatten().copied().collect();
    let ce = crate::oracle::solve(&flat, &[0.0, 0.0, 1.0, 0.0]);
    let cl = crate::oracle::solve(&flat, &[0.0, 0.0, 0.0, 1.0]);
    let (vee, vel, vll) = (ce[2], 0.5 * (ce[3] + cl[2]), cl[3]);
    let (eta, lam) = (theta[2], theta[3]);
    let unit =
        (vll * eta * eta - 2.0 * vel * eta * lam + vee * lam * lam) / (vee * vll - vel * vel);
    let mut t = SkewTFit::new();
    for (k, want) in [
        (1.0 - 1e-9, TStatus::Identified),
        (1.0 + 1e-9, TStatus::ShapeUnidentified),
    ] {
        t.kappa = unit / WALD2_95 * k;
        assert_eq!(t.shape_status(&theta, false), want, "{k}");
    }
}

/// The first row at which the start's try, made row by row as
/// `try_start` makes it, is taken, and its fit.
fn first_start(ys: &[f64]) -> Option<(usize, [f64; 4])> {
    let mut st = Start::default();
    ys.iter().enumerate().find_map(|(i, &y)| {
        st.push(y, 1.0, usize::MAX);
        st.fit(&SkewTLikelihood, None).map(|f| (i + 1, f.0))
    })
}

/// A maximum held on the skew's edge is a start only where the likelihood
/// itself pins it there, from both sides. The first 30 rows of a skewed
/// t(5) at `λ = 0.3` have their maximum on `(η, λ) = (0, 0.99)`, where the
/// information, the skew's grown as `1/(1 − |λ|)`, reads the skew's
/// standard error under 1/4: the start took it, and the stream was still
/// withheld as not converged 6,000 rows on. The profile at `λ` a trust
/// radius inside the edge is not below the edge by `χ²₁(0.95)`, so that
/// try waits; the stream starts off the edge and is converged, at its
/// maximum, by row 96. The same 30 rows twenty times over pin the edge,
/// and start there.
#[test]
fn a_maximum_on_the_skews_edge_is_a_start_only_where_its_profile_pins_it() {
    let ys = rows(6000, 900, 5, 0.3, 0.0, 1.0);
    // The rows' likelihood at row 30 has a maximum on the edge, which the
    // tries before it, each from the last's maximum, reached; there the
    // information read both standard errors under 1/4, and the 95% region
    // of the two free coordinates inside the trust radius: the start took it.
    let mut st = Start::default();
    for &y in &ys[..30] {
        st.push(y, 1.0, usize::MAX);
    }
    let mut lo = [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, -LAM_MAX];
    let mut hi = [f64::INFINITY, f64::INFINITY, ETA_MAX, LAM_MAX];
    // The start those tries took (before review 584 B3c), to 1e-4: a local
    // maximum of the rows' likelihood (from their median and MAD the
    // ascent finds an interior one, `λ` 0.5).
    let near = [-0.1769, 0.0830, 0.0, 0.99];
    let w = 30.0;
    let top = st
        .ascend(&SkewTLikelihood, near, &mut lo, &mut hi, w, 1.0 / w)
        .expect("a maximum");
    assert_eq!(
        (top.theta[2], top.theta[3]),
        (0.0, LAM_MAX),
        "{:?}",
        top.theta
    );
    let (_, h, _, _) = exact(&ys[..30], 1.0, &top.theta);
    let open = [true, true, false, true];
    for e in [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]] {
        let x = chol_solve(&full(&h), &e, open).unwrap();
        let se = dot(&e, &x).sqrt();
        assert!(se < 0.25, "{se}");
    }
    assert!(1.0 / w <= crate::dist_fit::trusted::TRUST_RADIUS2 / CHI2_95[1]);
    // Its profile does not pin it: from that maximum the try waits. The
    // same rows twenty times over have the same maximum and twenty times
    // the evidence for it, and there it is a start.
    let mut twenty = Start::default();
    for _ in 0..20 {
        for &y in &ys[..30] {
            twenty.push(y, 1.0, usize::MAX);
        }
    }
    st.cand = top.theta.to_vec();
    twenty.cand = top.theta.to_vec();
    assert!(st.fit(&SkewTLikelihood, None).is_none());
    let (th, _) = twenty.fit(&SkewTLikelihood, None).expect("a start");
    assert_eq!(th[3], LAM_MAX, "{th:?}");
    let (row, th) = first_start(&ys).expect("a start");
    assert!(row > 30 && th[3].abs() < LAM_MAX, "{row}: {th:?}");

    let mut m = DistFit::new(cfg(f64::INFINITY)).unwrap();
    let mut last_withheld = 0;
    for (i, &y) in ys.iter().enumerate() {
        m.step(&[], &[Some(y)], 1.0, 1.0);
        if m.withheld(0) == Some(DistWithheld::NotConverged) {
            last_withheld = i + 1;
        }
    }
    // Measured: the start at row 48 (`λ` 0.53, `η` on its own edge, the
    // tail's, which is a member), converged from row 96.
    assert!(last_withheld < 1000, "withheld to row {last_withheld}");
    let th = theta(&m);
    let free = free_at(&th, &exact(&ys, 1.0, &th).0, false);
    let (dec, noise) = exact_decrement(&ys, 1.0, &th, free);
    // Measured 0.065 against a bound of 9.5.
    assert!(dec < 0.05 * noise * CHI2_95[3], "{dec}");
    assert!((th[3] - 0.3).abs() < 0.06, "{th:?}");
}
