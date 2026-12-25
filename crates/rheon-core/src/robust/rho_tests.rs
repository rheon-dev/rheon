//! What an adaptive try reads its leverages at (`rho_at`), the fit's variance
//! per row of information in units of its scale, against its definitions; and
//! when a quantile fit's predictions are known to within the noise it fits
//! (`leans`), against the closed form of the count it needs.

use super::*;
use crate::huber_refit::Rows;

fn cfg(loss: RobustLoss, huber_scale: HuberScale, norm: crate::HuberNorm) -> RobustCfg {
    RobustCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        loss,
        ridge: 1e-6,
        standardize: false,
        min_weight: 1.0,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        quantile_eps: 1e-3,
        huber_scale,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm,
    }
}

/// `rho_at` of the residuals `r` at the fit's weights `v` and the scale's `vs`,
/// over as many rows.
fn rho(m: &Robust, r: &[f64], v: &[f64], vs: &[f64], k: usize) -> f64 {
    let nf = 1;
    let buf = vec![0.0; r.len() * (nf + 4)];
    let ages = vec![0.0; r.len()];
    let rows = Rows::new(&buf, &ages, nf);
    m.rho_at(&rows, r, v, vs, k)
}

/// The weighted median of `a`: the least value with half the weight at or
/// below it.
fn median(a: &[f64], v: &[f64]) -> f64 {
    let mut pairs: Vec<(f64, f64)> = a.iter().copied().zip(v.iter().copied()).collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let half: f64 = 0.5 * v.iter().sum::<f64>();
    let mut cum = 0.0;
    for (x, w) in pairs {
        cum += w;
        if cum >= half {
            return x;
        }
    }
    f64::NAN
}

/// The median of `|Z|` for a standard normal `Z`, the constant a median
/// absolute residual is divided by to estimate a standard deviation.
const Q3: f64 = 0.674_489_750_196_081_7;

fn scale(kind: HuberScale, abs: &[f64], v: &[f64]) -> f64 {
    match kind {
        HuberScale::Mad => median(abs, v) / Q3,
        HuberScale::Rms => {
            let num: f64 = abs.iter().zip(v).map(|(a, w)| w * a * a).sum();
            (num / v.iter().sum::<f64>()).sqrt()
        }
    }
}

/// `E[ψ²] / (s·E[ψ']/s)²` in units of the scale: `(Σvψ²/Σv) / (s·Σvψ'/Σv)²`.
fn ratio(r: &[f64], v: &[f64], s: f64, psi: impl Fn(f64) -> (f64, f64)) -> f64 {
    let sv: f64 = v.iter().sum();
    let (mut s2, mut s1) = (0.0, 0.0);
    for (&ri, &vi) in r.iter().zip(v) {
        let (p, dp) = psi(ri);
        s2 += vi * p * p;
        s1 += vi * dp;
    }
    (s2 / sv) / (s * s1 / sv).powi(2)
}

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: {got} against {want}"
    );
}

const R: [f64; 9] = [0.1, -0.4, 0.9, -1.6, 2.5, -3.6, 4.9, -6.4, 0.25];
const V: [f64; 9] = [1.0, 0.5, 1.5, 1.0, 0.75, 1.25, 0.5, 1.0, 2.0];
const VS: [f64; 9] = [0.5, 2.0, 0.25, 1.0, 1.5, 0.5, 2.5, 1.0, 0.75];

#[test]
fn under_huber_it_is_the_m_estimators_variance_at_its_cut() {
    let delta = 1.3;
    let abs: Vec<f64> = R.iter().map(|r| r.abs()).collect();
    for kind in [HuberScale::Mad, HuberScale::Rms] {
        let m = Robust::new(cfg(
            RobustLoss::Huber { delta },
            kind,
            crate::HuberNorm::Huber,
        ))
        .unwrap();
        let s = scale(kind, &abs, &VS);
        let cut = delta * s;
        let want = ratio(&R, &V, s, |t| {
            (t.clamp(-cut, cut), if t.abs() < cut { 1.0 } else { 0.0 })
        });
        close(rho(&m, &R, &V, &VS, 2), want, 1e-12, "huber");
    }
}

/// A residual at the cut moves nothing: its `ψ'` is that of the clipped side.
#[test]
fn a_residual_at_the_cut_counts_as_clipped() {
    let m = Robust::new(cfg(
        RobustLoss::Huber { delta: 1.0 },
        HuberScale::Rms,
        crate::HuberNorm::Huber,
    ))
    .unwrap();
    let r = [2.0, -2.0, 2.0, -2.0];
    let v = [1.0; 4];
    assert_eq!(rho(&m, &r, &v, &v, 2), f64::INFINITY);
}

/// A redescending norm's `ψ(r) = w(r/s)·r`, with `ψ'` of the biweight:
/// `(1 − u²)(1 − 5u²)`, `u = r/(δs)`.
#[test]
fn under_a_redescending_norm_it_reads_that_norms_psi() {
    let delta = 4.7;
    let abs: Vec<f64> = R.iter().map(|r| r.abs()).collect();
    for kind in [HuberScale::Mad, HuberScale::Rms] {
        let m = Robust::new(cfg(
            RobustLoss::Huber { delta },
            kind,
            crate::HuberNorm::Tukey,
        ))
        .unwrap();
        let s = scale(kind, &abs, &VS);
        let want = ratio(&R, &V, s, |t| {
            let u = t.abs() / s / delta;
            if u < 1.0 {
                let d = 1.0 - u * u;
                (t * d * d, d * (1.0 - 5.0 * u * u))
            } else {
                (0.0, 0.0)
            }
        });
        close(rho(&m, &R, &V, &VS, 2), want, 1e-6, "tukey");
    }
}

/// The share of the fit's weight inside a window of half-width `h` about zero,
/// over `2h`, is the density there.
fn quantile_want(tau: f64, eps: f64, kind: HuberScale, k: usize, r: &[f64]) -> f64 {
    let signed = match kind {
        HuberScale::Mad => {
            let med = median(r, &VS);
            let dev: Vec<f64> = r.iter().map(|x| (x - med).abs()).collect();
            median(&dev, &VS) / Q3
        }
        HuberScale::Rms => scale(kind, r, &VS),
    };
    let med = median(r, &V);
    let spread: Vec<f64> = r.iter().map(|x| (x - med).abs()).collect();
    let spread_scale = scale(kind, &spread, &V);
    let sv: f64 = V.iter().sum();
    let sq: f64 = V.iter().map(|w| w * w).sum();
    let n = sv * sv / sq;
    let rate = ((k as f64 + n.max(1.0).ln()) / n).powf(0.4).min(1.0);
    let h = signed * eps.max(rate);
    let inside: f64 = r
        .iter()
        .zip(&V)
        .filter(|(x, _)| x.abs() < h)
        .map(|(_, w)| w)
        .sum();
    let f = inside / (2.0 * h * sv);
    tau * (1.0 - tau) / (f * spread_scale).powi(2)
}

#[test]
fn under_the_quantile_loss_it_reads_the_density_in_the_band() {
    for kind in [HuberScale::Mad, HuberScale::Rms] {
        for tau in [0.2, 0.8] {
            for k in [1, 4] {
                for eps in [1e-3, 0.9] {
                    let mut c = cfg(RobustLoss::Quantile { tau }, kind, crate::HuberNorm::Huber);
                    c.quantile_eps = eps;
                    let m = Robust::new(c).unwrap();
                    let shifted = R.map(|x| x + 0.7);
                    let want = quantile_want(tau, eps, kind, k, &shifted);
                    assert!(want.is_finite() && want > 0.0);
                    close(
                        rho(&m, &shifted, &V, &VS, k),
                        want,
                        1e-12,
                        &format!("{kind:?} tau {tau} k {k} eps {eps}"),
                    );
                }
            }
        }
    }
}

/// A residual on the band's edge is outside it: with every residual there, the
/// band holds no weight and the variance is unbounded.
#[test]
fn a_residual_on_the_bands_edge_is_outside_it() {
    let mut c = cfg(
        RobustLoss::Quantile { tau: 0.5 },
        HuberScale::Rms,
        crate::HuberNorm::Huber,
    );
    c.quantile_eps = 1.0;
    let m = Robust::new(c).unwrap();
    let r = [3.0, -3.0, 3.0, -3.0];
    let v = [1.0; 4];
    assert_eq!(rho(&m, &r, &v, &v, 2), f64::INFINITY);
}

/// With no scale, or a scale of the residuals' spread of none, there is no
/// ratio to read and it is 1.
#[test]
fn without_a_scale_the_ratio_is_one() {
    let v = [1.0; 4];
    for kind in [HuberScale::Mad, HuberScale::Rms] {
        let huber = Robust::new(cfg(
            RobustLoss::Huber { delta: 1.3 },
            kind,
            crate::HuberNorm::Huber,
        ))
        .unwrap();
        assert_eq!(rho(&huber, &[0.0; 4], &v, &v, 2), 1.0);
        let quantile = Robust::new(cfg(
            RobustLoss::Quantile { tau: 0.5 },
            kind,
            crate::HuberNorm::Huber,
        ))
        .unwrap();
        assert_eq!(rho(&quantile, &[0.0; 4], &v, &v, 2), 1.0);
    }
    // Equal residuals have a scale about zero, and no spread about their own
    // median.
    let quantile = Robust::new(cfg(
        RobustLoss::Quantile { tau: 0.5 },
        HuberScale::Rms,
        crate::HuberNorm::Huber,
    ))
    .unwrap();
    assert_eq!(rho(&quantile, &[2.0; 4], &v, &v, 2), 1.0);
}

/// Through the origin the count a fit leans on is `n ≥ 2k + 1`, exactly; with
/// an intercept it is the larger root of `n² − (2k + 1)n + (k + 1) = 0`, past
/// `n = k + 1`, where no variance is defined.
#[test]
fn a_fit_leans_from_the_count_at_which_its_variance_is_the_noise() {
    for k in 1..=12_usize {
        let n = (2 * k + 1) as f64;
        assert!(Robust::leans(n, k, false), "k {k}: {n} rows");
        assert!(!Robust::leans(n - 1e-9, k, false), "k {k}: under {n} rows");
        let b = (2 * k + 1) as f64;
        let root = (b + (b * b - 4.0 * (k + 1) as f64).sqrt()) / 2.0;
        if k > 1 {
            assert!(Robust::leans(root + 1e-9, k, true), "k {k}: {root} rows");
            assert!(!Robust::leans(root - 1e-9, k, true), "k {k}: under {root}");
        }
        for rows in [0.0, 1.0, k as f64, (k + 1) as f64, f64::NAN] {
            assert!(!Robust::leans(rows, k, true), "k {k}: {rows} rows");
            assert!(!Robust::leans(rows, k, false), "k {k}: {rows} rows");
        }
    }
    // The counts the rule names: seven at three coefficients, 23 at eleven.
    assert!(!Robust::leans(6.0, 3, true) && Robust::leans(7.0, 3, true));
    assert!(!Robust::leans(22.0, 11, true) && Robust::leans(23.0, 11, true));
    // One coefficient with an intercept has no slope to estimate, and leans
    // once a variance is defined.
    assert!(Robust::leans(2.5, 1, true));
}

/// The ratio is of the residuals' own scale: the same residuals in smaller
/// units read the same.
#[test]
fn a_redescending_norms_ratio_does_not_depend_on_the_units() {
    let m = Robust::new(cfg(
        RobustLoss::Huber { delta: 4.7 },
        HuberScale::Mad,
        crate::HuberNorm::Tukey,
    ))
    .unwrap();
    let want = rho(&m, &R, &V, &VS, 2);
    for unit in [1e-6, 1e-3, 1e3] {
        let small = R.map(|x| x * unit);
        close(
            rho(&m, &small, &V, &VS, 2),
            want,
            1e-6,
            &format!("unit {unit}"),
        );
    }
}
