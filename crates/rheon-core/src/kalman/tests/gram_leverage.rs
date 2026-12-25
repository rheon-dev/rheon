//! The Gram leverage Cook's distance and DFBETAS read from a Kalman filter
//! (PLAN 546, the mutants of 919dd7486): per target `h = x̃' P⁻ x̃ / R`, `G⁻¹ x̃ =
//! P⁻ x̃ / R` and `diag(G⁻¹) = diag(P⁻) / R` in the caller's units, `x̃ =
//! [1, x]`, `P⁻` the covariance carried to the row's clock (the transition,
//! and the process noise for the clock since the last observation).
//!
//! Where the recursion is short enough to write out (unstandardized) each
//! number is held to it. Where it is not (standardized, whose `P` is kept in
//! the anchor's coordinates and carried to the current ones, and a transition
//! that couples the slots there), the readers hold each other: the row's
//! `h` is the quadratic form its own vector `G⁻¹ x̃` makes with `x̃`; the
//! vectors for the unit rows `[1, e_i]` and `[1, 0]` give the whole
//! covariance, which is symmetric and has the `diag(G⁻¹)` read beside them
//! as its diagonal; `h` is the row's error inflation's square less 1; and
//! carried over no clock the diagonal is `coef_variance`'s.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    (0..12).map(|_| lcg(s)).sum::<f64>() - 6.0
}

#[allow(clippy::too_many_arguments)]
fn kcfg(
    k_feat: usize,
    m: usize,
    fit_intercept: bool,
    standardize: bool,
    revert: Vec<f64>,
    share_p: bool,
    units: bool,
) -> KalmanCfg {
    KalmanCfg {
        n_features: k_feat,
        n_targets: m,
        fit_intercept,
        decay: Decay::Halflife(40.0),
        half_life: vec![30.0],
        q: None,
        obs_var: if units { None } else { Some(0.4) },
        p0: 2.0,
        share_p,
        min_weight: 0.0,
        revert_half_life: revert,
        standardize,
        min_weight_holds_learning: false,
        noise_units: units,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: units,
    }
}

/// A stream whose features drift, so the standardizer's moments leave the
/// anchor's and the transition couples the slots: the clock is irregular,
/// the second target misses rows and its last few.
fn feed(m: &mut Kalman, n: usize, seed: u64) {
    let mut s = seed;
    let k = m.cfg.n_features;
    let n_t = m.cfg.n_targets;
    for t in 0..n {
        let tt = t as f64;
        let x: Vec<f64> = (0..k)
            .map(|i| match i % 3 {
                0 => 0.04 * tt + normal(&mut s),
                1 => 2.0 * normal(&mut s) - 3.0,
                _ => 5.0 - 0.03 * tt + 0.5 * normal(&mut s),
            })
            .collect();
        let d = match t {
            0 => 0.0,
            _ if t % 7 == 3 => 2.5,
            _ => 1.0,
        };
        let ys: Vec<Option<f64>> = (0..n_t)
            .map(|j| {
                let gap = j > 0 && (t % 4 == j % 4 || t >= n - 3);
                (!gap).then(|| 1.0 + 0.5 * x[0] - 0.3 * x[1 % k] + 0.4 * normal(&mut s))
            })
            .collect();
        m.step(&x, &ys, d, 1.0);
    }
}

fn read(m: &Kalman, x: &[f64], d: f64, need_vec: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut h, mut g, mut dg) = (Vec::new(), Vec::new(), Vec::new());
    assert!(m.row_gram_leverage_into(x, d, need_vec, &mut h, &mut g, &mut dg));
    (h, g, dg)
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(a.abs()).max(1e-12)
}

/// The row `[1, x]` (or `x` through the origin) in the caller's units.
fn tilde(m: &Kalman, x: &[f64]) -> Vec<f64> {
    let mut z = Vec::new();
    if m.cfg.fit_intercept {
        z.push(1.0);
    }
    z.extend_from_slice(x);
    z
}

/// Every form held to itself: see the module docs.
fn hold_to_itself(m: &Kalman, what: &str) {
    let (k, nt, kf) = (m.cfg.k_total(), m.cfg.n_targets, m.cfg.n_features);
    let x0: Vec<f64> = (0..kf).map(|i| 0.7 - 1.1 * i as f64).collect();
    for d in [0.0, 0.7, 4.0] {
        let tag = format!("{what} d {d}");
        let (h, g, dg) = read(m, &x0, d, true);
        let (h_no, _, _) = read(m, &x0, d, false);
        assert_eq!(h.len(), nt);
        assert_eq!(
            h_no.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{tag}: h with and without the vectors"
        );
        assert_eq!((g.len(), dg.len()), (nt * k, nt * k), "{tag}");
        // The covariance by its columns: `[1, 0]` and `[1, e_i]`, or `e_i`.
        let base = vec![0.0; kf];
        let (_, g_base, _) = read(m, &base, d, true);
        let cols: Vec<Vec<f64>> = (0..kf)
            .map(|i| {
                let mut e = vec![0.0; kf];
                e[i] = 1.0;
                read(m, &e, d, true).1
            })
            .collect();
        let mut infl = Vec::new();
        assert!(m.row_error_inflation_into(&x0, d, &mut infl));
        for j in 0..nt {
            let pi = if m.cfg.share_p { 0 } else { j };
            let z = tilde(m, &x0);
            let form: f64 = z
                .iter()
                .zip(&g[j * k..(j + 1) * k])
                .map(|(a, b)| a * b)
                .sum();
            assert!(
                h[j].is_finite() && h[j] > 0.0,
                "{tag} target {j}: h {}",
                h[j]
            );
            assert!(
                close(form, h[j], 1e-9),
                "{tag} target {j}: x'G⁻¹x {form} vs h {}",
                h[j]
            );
            let w = m.readout_weight(pi, None);
            let from_inflation = (infl[j] * infl[j] - 1.0) / w;
            assert!(
                close(from_inflation, h[j], 1e-9),
                "{tag} target {j}: inflation {from_inflation} vs h {}",
                h[j]
            );
            // `cov[a][b]`.
            let off = usize::from(m.cfg.fit_intercept);
            let mut cov = vec![0.0; k * k];
            for a in 0..k {
                if off == 1 {
                    cov[a * k] = g_base[j * k + a];
                }
                for i in 0..kf {
                    let col = cols[i][j * k + a] - if off == 1 { g_base[j * k + a] } else { 0.0 };
                    cov[a * k + off + i] = col;
                }
            }
            for a in 0..k {
                assert!(
                    close(cov[a * k + a], dg[j * k + a], 1e-8),
                    "{tag} target {j}: diag[{a}] {} vs the vectors' {}",
                    dg[j * k + a],
                    cov[a * k + a]
                );
                assert!(dg[j * k + a] > 0.0, "{tag}: diag[{a}] {}", dg[j * k + a]);
                for b in 0..a {
                    let scale = (cov[a * k + a] * cov[b * k + b]).sqrt();
                    assert!(
                        (cov[a * k + b] - cov[b * k + a]).abs() <= 1e-8 * scale,
                        "{tag} target {j}: cov[{a},{b}] {} vs {}",
                        cov[a * k + b],
                        cov[b * k + a]
                    );
                }
            }
        }
    }
}

/// **The readers hold each other, over every form the filter takes**:
/// through the origin or with an intercept, standardized or not, a random
/// walk, one reversion half-life, and a different one for each slot (the
/// transition coupled by the standardizer's drift), a noise fixed or
/// learned, one covariance or one a target.
#[test]
fn the_gram_leverage_holds_to_itself_over_every_form() {
    for fit_intercept in [true, false] {
        for standardize in [true, false] {
            for (rname, revert) in [
                ("walk", vec![f64::INFINITY]),
                ("one", vec![20.0]),
                ("each", vec![f64::INFINITY, 25.0, 60.0, 15.0, 40.0]),
            ] {
                let k = 3 + usize::from(fit_intercept);
                let revert = if revert.len() == 5 {
                    revert[..k].to_vec()
                } else {
                    revert
                };
                for (share_p, units) in [(false, true), (true, true), (false, false)] {
                    let c = kcfg(
                        3,
                        2,
                        fit_intercept,
                        standardize,
                        revert.clone(),
                        share_p,
                        units,
                    );
                    // A discount from the half-life, or an explicit process
                    // noise, one variance a slot.
                    for q in [None, Some([0.01, 0.02, 0.005, 0.03][..k].to_vec())] {
                        let mut c = c.clone();
                        c.q = q.clone();
                        let mut m = Kalman::new(c).unwrap();
                        feed(&mut m, 140, 29);
                        let what = format!(
                            "intercept {fit_intercept} std {standardize} revert {rname} share_p {share_p} units {units} q {q:?}"
                        );
                        hold_to_itself(&m, &what);
                    }
                }
            }
        }
    }
}

/// One target's recursion, written out as the module doc gives it: `b <-
/// Phi b`, `P <- Phi P Phi` on every row, the process noise `Q D²` for the
/// clock `D` since the target was observed charged on the row that observes
/// it (on a reverting slot `D²` is `((1 − 2^(−D/r)) / θ)²`), the gain `P z /
/// (z' P z + R / w)`. `prior` is the `P⁻` a row read at clock step `d` sees.
struct Recursion {
    p: Vec<f64>,
    cap: f64,
    k: usize,
}

impl Recursion {
    fn new(k: usize, p0: f64, r: f64) -> Self {
        let mut p = vec![0.0; k * k];
        for i in 0..k {
            p[i * k + i] = p0 * r;
        }
        Self { p, cap: p0 * r, k }
    }

    /// Age `P` across clock step `d` by the eigen-direction capped discount
    /// step and return `P⁻`.
    fn carry(&mut self, d: f64, coef_hl: f64) -> Vec<f64> {
        if d == 0.0 {
            return self.p.clone();
        }
        let k = self.k;
        super::oracle_eigen_discount(&mut self.p, k, &[coef_hl], &vec![1.0; k], d, self.cap);
        self.p.clone()
    }

    /// The row observed: take `P⁻`, then the gain's step.
    fn observe(&mut self, prior: Vec<f64>, z: &[f64], r: f64, w: f64) {
        let k = self.k;
        self.p = prior;
        let pz: Vec<f64> = (0..k)
            .map(|a| (0..k).map(|e| self.p[a * k + e] * z[e]).sum())
            .collect();
        let s_inn: f64 = z.iter().zip(&pz).map(|(a, e)| a * e).sum::<f64>() + r / w;
        for a in 0..k {
            for e in 0..k {
                self.p[a * k + e] -= pz[a] * pz[e] / s_inn;
            }
        }
    }
}

/// **Unstandardized, every number of the three is the recursion's**, row by
/// row: three slots reverting at their own half-lives (a random walk for the
/// intercept), an irregular clock, rows of no weight, and two targets, the
/// second observed on its own rows, so that its `P⁻` is its own and each
/// target's slot is `j * k`.
#[test]
fn unstandardized_the_three_are_the_recursions() {
    let (r, coef_hl, k) = (0.3, 40.0, 3);
    let revert = [f64::INFINITY, 25.0, 60.0];
    let mut c = kcfg(2, 2, true, false, revert.to_vec(), false, false);
    c.obs_var = Some(r);
    c.half_life = vec![coef_hl];
    c.p0 = 2.0;
    let mut m = Kalman::new(c).unwrap();
    let mut rec = [Recursion::new(k, 2.0, r), Recursion::new(k, 2.0, r)];
    let mut s = 17u64;
    let mut checked = 0;
    for i in 0..300 {
        let x = [3.0 * lcg(&mut s) - 1.5, 1.0 + lcg(&mut s)];
        let d = match i {
            0 => 0.0,
            _ if i % 7 == 3 => 4.0,
            _ => 1.0,
        };
        let w = if i % 11 == 5 { 0.0 } else { 1.0 };
        let ys = [
            (i % 13 != 8).then(|| 0.5 + x[0] - 2.0 * x[1] + 0.4 * lcg(&mut s)),
            (i % 3 == 1 && i > 40).then(|| 1.5 - x[0] + 0.4 * lcg(&mut s)),
        ];
        let z = [1.0, x[0], x[1]];
        let priors = [rec[0].carry(d, coef_hl), rec[1].carry(d, coef_hl)];
        let (h, g, dg) = read(&m, &x, d, true);
        let (h2, _, _) = read(&m, &x, d, false);
        assert_eq!(
            h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            h2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        for j in 0..2 {
            let prior = &priors[j];
            let pz: Vec<f64> = (0..k)
                .map(|a| (0..k).map(|e| prior[a * k + e] * z[e]).sum())
                .collect();
            let zpz: f64 = z.iter().zip(&pz).map(|(a, e)| a * e).sum();
            // A target never observed has no covariance to read yet.
            let sized = prior.iter().any(|v| *v != 0.0);
            assert!(sized);
            assert!(
                close(h[j], zpz / r, 1e-11),
                "row {i} target {j}: h {} vs {}",
                h[j],
                zpz / r
            );
            for a in 0..k {
                assert!(
                    close(g[j * k + a], pz[a] / r, 1e-10),
                    "row {i} target {j}: G⁻¹x[{a}] {} vs {}",
                    g[j * k + a],
                    pz[a] / r
                );
                assert!(
                    close(dg[j * k + a], prior[a * k + a] / r, 1e-11),
                    "row {i} target {j}: diag[{a}] {} vs {}",
                    dg[j * k + a],
                    prior[a * k + a] / r
                );
            }
        }
        checked += 1;
        m.step(&x, &ys, d, w);
        for j in 0..2 {
            if let (Some(_), true) = (ys[j], w > 0.0) {
                let prior = priors[j].clone();
                rec[j].observe(prior, &z, r, w);
            }
        }
    }
    assert_eq!(checked, 300);
}

/// **With an explicit process noise the prior is `Φ P Φ + diag(q·D)`**,
/// unstandardized: `Φ = diag(2^(-d/r))` and `D = (1 − φ^(2d)) / (1 − φ²)`
/// with `φ = 2^(-1/r)` the reverting slot's variance over the clock step
/// `d`, `d` itself on a random walk, and no noise over no clock. In units of
/// the noise `q` is measured against it, `q / R`.
#[test]
fn with_a_process_noise_the_three_are_the_priors_quadratic_forms() {
    let revert = [f64::INFINITY, 25.0, 6.0];
    let q = [0.01, 0.02, 0.005];
    let k = 3;
    for units in [false, true] {
        let mut c = kcfg(2, 2, true, false, revert.to_vec(), false, units);
        c.q = Some(q.to_vec());
        if !units {
            c.obs_var = Some(0.3);
        }
        let mut m = Kalman::new(c).unwrap();
        let mut s = 41u64;
        let mut checked = 0;
        for i in 0..60 {
            let x = [3.0 * lcg(&mut s) - 1.5, 1.0 + lcg(&mut s)];
            let d = match i % 5 {
                _ if i == 0 => 0.0,
                1 => 0.0,
                3 => 4.0,
                _ => 0.6,
            };
            let z = [1.0, x[0], x[1]];
            let (h, g, dg) = read(&m, &x, d, true);
            for j in 0..2 {
                let r = m.readiness_noise(j);
                let p = m.cov(j).to_vec();
                if r.is_nan() || p.iter().all(|v| *v == 0.0) {
                    continue;
                }
                let phi: Vec<f64> = revert.iter().map(|h| 0.5f64.powf(d / h)).collect();
                let mut prior = vec![0.0; k * k];
                for a in 0..k {
                    for b in 0..k {
                        prior[a * k + b] = phi[a] * p[a * k + b] * phi[b];
                    }
                    let spread = if revert[a].is_infinite() {
                        d
                    } else {
                        let one = 0.5f64.powf(1.0 / revert[a]);
                        (1.0 - one.powf(2.0 * d)) / (1.0 - one * one)
                    };
                    let noise = if units { q[a] / r } else { q[a] };
                    if p[a * k + a] != 0.0 {
                        prior[a * k + a] += noise * spread;
                    }
                }
                let over = if units { 1.0 } else { r };
                let pz: Vec<f64> = (0..k)
                    .map(|a| (0..k).map(|b| prior[a * k + b] * z[b]).sum())
                    .collect();
                let zpz: f64 = z.iter().zip(&pz).map(|(a, b)| a * b).sum();
                let tag = format!("units {units} row {i} target {j} d {d}");
                assert!(
                    close(h[j], zpz / over, 1e-10),
                    "{tag}: {} {}",
                    h[j],
                    zpz / over
                );
                for a in 0..k {
                    assert!(
                        close(g[j * k + a], pz[a] / over, 1e-9),
                        "{tag} [{a}]: {} {}",
                        g[j * k + a],
                        pz[a] / over
                    );
                    assert!(
                        close(dg[j * k + a], prior[a * k + a] / over, 1e-10),
                        "{tag} [{a}]: {} {}",
                        dg[j * k + a],
                        prior[a * k + a] / over
                    );
                }
                checked += 1;
            }
            let y = 0.5 + x[0] - 2.0 * x[1] + 0.4 * normal(&mut s);
            let y2 = (i % 3 != 2).then(|| 1.5 - x[0] + 0.4 * normal(&mut s));
            m.step(&x, &[Some(y), y2], d, 1.0);
        }
        assert!(checked > 100, "units {units}: {checked}");
    }
}

/// Nothing is read before the filter has what it reads against: a covariance
/// not yet sized and a noise not yet known (a learned one, before any row),
/// or a noise not yet known beside a covariance the first row sized (a
/// learned one, whose first residual is the first the filter can make).
#[test]
fn nothing_is_read_before_there_is_a_covariance_and_a_noise() {
    let x = [0.4, -1.2, 2.0];
    let none = |m: &Kalman, what: &str| {
        for need_vec in [false, true] {
            let (h, g, dg) = read(m, &x, 1.0, need_vec);
            assert!(h.iter().all(|v| v.is_nan()), "{what}: {h:?}");
            assert!(g.iter().chain(&dg).all(|v| v.is_nan()), "{what}: {g:?}");
        }
    };
    // Learned noise, no row: neither.
    let m = Kalman::new(kcfg(3, 2, true, false, vec![f64::INFINITY], false, true)).unwrap();
    assert!(m.is_unsized(0) && m.readiness_noise(0).is_nan());
    none(&m, "no row, no noise");
    // Learned noise, one row: `P` is sized and there is no noise.
    for standardize in [false, true] {
        let mut m = Kalman::new(kcfg(
            3,
            2,
            true,
            standardize,
            vec![f64::INFINITY],
            false,
            true,
        ))
        .unwrap();
        m.step(&[1.0, 2.0, 3.0], &[Some(1.0), Some(2.0)], 0.0, 1.0);
        assert!(m.readiness_noise(0).is_nan(), "no noise after one row");
        none(&m, "one row, noise unknown");
    }
}

/// Carried over no clock, the diagonal the vectors read is `coef_variance`'s,
/// the posterior's `T P Tᵀ` in the caller's units over the noise: the one
/// number here that another reader of the state gives without the carry.
#[test]
fn over_no_clock_the_diagonal_is_the_posterior_variance() {
    for fit_intercept in [true, false] {
        for standardize in [true, false] {
            for units in [true, false] {
                let mut m = Kalman::new(kcfg(
                    3,
                    1,
                    fit_intercept,
                    standardize,
                    vec![f64::INFINITY],
                    false,
                    units,
                ))
                .unwrap();
                feed(&mut m, 120, 5);
                let Some(crate::CoefVariance::Absolute(var)) = m.coef_variance() else {
                    panic!("kalman's variances are absolute");
                };
                let k = m.cfg.k_total();
                let (_, _, dg) = read(&m, &[0.3, 0.1, -0.5], 0.0, true);
                let noise = m.readiness_noise(0);
                for a in 0..k {
                    assert!(
                        close(dg[a] * noise, var[0][a], 1e-9),
                        "intercept {fit_intercept} std {standardize} units {units} slot {a}: {} vs {}",
                        dg[a] * noise,
                        var[0][a]
                    );
                }
            }
        }
    }
}

/// `predict` is what the step would predict, a prior slope not yet in the
/// coordinates read as an offset on the raw feature: standardized with a
/// `coef_prior`, from the first rows (a slope is sized when its scale is
/// usable) on, random walk and reverting alike.
#[test]
fn a_prediction_reads_the_prior_slopes_not_yet_sized() {
    for revert in [vec![f64::INFINITY], vec![f64::INFINITY, 30.0, 50.0]] {
        let mut c = kcfg(2, 1, true, true, revert.clone(), false, true);
        c.coef_prior = Some(vec![vec![0.5, 2.0, -1.0]]);
        c.p0 = 0.5;
        let mut m = Kalman::new(c).unwrap();
        let mut s = 3u64;
        let mut offset_seen = 0;
        for t in 0..30 {
            let x = [10.0 + normal(&mut s), 4.0 + normal(&mut s)];
            let d = if t == 0 { 0.0 } else { 1.0 };
            let y = 1.0 + 2.0 * x[0] - x[1] + 0.2 * normal(&mut s);
            let got = m.predict(&x, d).pred[0];
            let want = m.clone().step(&x, &[Some(y)], d, 1.0).pred[0];
            assert_eq!(got.is_nan(), want.is_nan(), "row {t} {revert:?}");
            if got.is_finite() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "row {t} {revert:?}: {got} vs {want}"
                );
                if m.prior_offset_now(0, &x) != 0.0 {
                    offset_seen += 1;
                }
            }
            m.step(&x, &[Some(y)], d, 1.0);
        }
        assert!(
            offset_seen > 0,
            "a prediction was made with a slope's prior unsized {revert:?}"
        );
    }
}
