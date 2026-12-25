//! The square-root form's primitives against their definitions: Carlson's
//! update is `P − P z zᵀ P / (zᵀ P z + r)`, the rotation takes `(a, b)` to
//! `(h, 0)`, the transition is `M P Mᵀ`, the noise is the covariance form's,
//! and the current-coordinate variances are the diagonal of `T P Tᵀ`.

use super::*;
use crate::kalman::{Decay, KalmanCfg, KalmanObs};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// A lower-triangular factor `L = Cᵀ`, row-major, with a diagonal of size.
fn factor(rng: &mut Rng, k: usize) -> Vec<f64> {
    let mut l = vec![0.0; k * k];
    for j in 0..k {
        for i in 0..=j {
            l[j * k + i] = rng.next() + if i == j { 2.0 } else { 0.0 };
        }
    }
    l
}

/// `P = C Cᵀ = Lᵀ L`, entry by entry.
fn product(l: &[f64], k: usize) -> Vec<f64> {
    (0..k * k)
        .map(|n| (0..k).map(|r| l[r * k + n / k] * l[r * k + n % k]).sum())
        .collect()
}

fn mul(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    (0..k * k)
        .map(|n| (0..k).map(|r| a[n / k * k + r] * b[r * k + n % k]).sum())
        .collect()
}

fn transpose(a: &[f64], k: usize) -> Vec<f64> {
    (0..k * k).map(|n| a[(n % k) * k + n / k]).collect()
}

fn assert_near(got: &[f64], want: &[f64], what: &str) {
    let size = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert_eq!(got.len(), want.len(), "{what}");
    for (n, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 1e-12 * size, "{what} [{n}]: {g} {w}");
    }
}

/// The update of the factor is the covariance's `P − P z zᵀ P / s`, at a
/// noise above 0 and at `r = 0`, an exact observation, where the directions
/// that do not see `z` yet are untouched.
#[test]
fn carlsons_update_is_the_covariance_update() {
    let mut rng = Rng(3);
    for k in 1..=5usize {
        for (r, zeros) in [(0.7, 0), (0.0, 0), (0.0, 1), (0.0, 2)] {
            if zeros >= k {
                continue;
            }
            let l = factor(&mut rng, k);
            // The first `zeros` entries of `f = Cᵀ z = L z` are 0: `z` is 0
            // there, `L` being lower triangular.
            let z: Vec<f64> = (0..k)
                .map(|i| if i < zeros { 0.0 } else { rng.next() + 0.3 })
                .collect();
            let mut f = vec![0.0; k];
            factor_f(&l, &z, &mut f);
            let p = product(&l, k);
            let pz: Vec<f64> = (0..k)
                .map(|i| (0..k).map(|j| p[i * k + j] * z[j]).sum())
                .collect();
            let s: f64 = r + z.iter().zip(&pz).map(|(a, b)| a * b).sum::<f64>();
            let want: Vec<f64> = (0..k * k)
                .map(|n| p[n] - pz[n / k] * pz[n % k] / s)
                .collect();
            let mut got = l.clone();
            carlson(&mut got, &f, r, &mut vec![0.0; k]);
            let size = p.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (n, (g, w)) in product(&got, k).iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-12 * size,
                    "k {k} r {r} zeros {zeros} [{n}]: {g} {w}"
                );
            }
        }
    }
}

/// The rotation is `(a / h, b / h)`, `h = sqrt(a² + b²)`, where the squares
/// leave the doubles as inside them.
#[test]
fn the_rotation_takes_the_pair_onto_its_first_entry() {
    for e in [1.0, 1e200, 1e-200, 1e-300] {
        for (a, b) in [
            (3.0, 4.0),
            (-5.0, 12.0),
            (1.0, 0.0),
            (0.0, 2.0),
            (-8.0, -6.0),
        ] {
            let (cs, sn) = rotation(a * e, b * e);
            let h = f64::hypot(a, b);
            assert!(
                (cs - a / h).abs() < 1e-15 && (sn - b / h).abs() < 1e-15,
                "({a}, {b}) at {e}: ({cs}, {sn})"
            );
        }
    }
    // Far apart, the square of the smaller underflows: still the pair's.
    let (cs, sn) = rotation(1e-200, 1e-160);
    assert!(
        (cs - 1e-40).abs() < 1e-52 && (sn - 1.0).abs() < 1e-15,
        "{cs} {sn}"
    );
}

/// `sqrt(Σ v²)` at every exponent, a value that is not finite as its size.
#[test]
fn the_safe_norm_holds_at_every_exponent() {
    let norm = |v: &[f64]| safe_norm(v.iter().copied());
    for e in [1.0, 1e200, 1e-200] {
        assert!((norm(&[3.0 * e, -4.0 * e]) / e - 5.0).abs() < 1e-13, "{e}");
        assert!(
            (norm(&[e, -7.0 * e, 2.0 * e]) / e - 54f64.sqrt()).abs() < 1e-13,
            "{e}"
        );
    }
    assert_eq!(norm(&[]), 0.0);
    assert_eq!(norm(&[0.0, 0.0]), 0.0);
    assert_eq!(norm(&[2.0, f64::NEG_INFINITY]), f64::INFINITY);
    assert!(norm(&[2.0, f64::NAN]).is_nan());
}

/// A uniform scale of `P` by `s²`, of its factor by `s`, entry by entry at
/// every length, the vector kernel taking 16 entries and more.
#[test]
fn a_uniform_scale_scales_every_entry() {
    for len in 1..=40usize {
        for s in [0.5, 1.5] {
            let p: Vec<f64> = (0..len).map(|i| i as f64 * 0.37 - 4.0).collect();
            let before = SIMD_SCALES.with(std::cell::Cell::get);
            let mut got = p.clone();
            scale_cov_uniform::<false>(&mut got, s);
            let want: Vec<f64> = p.iter().map(|v| v * (s * s)).collect();
            assert_eq!(got, want, "covariance, len {len}");
            let mut got = p.clone();
            scale_cov_uniform::<true>(&mut got, s);
            let want: Vec<f64> = p.iter().map(|v| v * s).collect();
            assert_eq!(got, want, "factor, len {len}");
            let vectored = SIMD_SCALES.with(std::cell::Cell::get) - before;
            assert_eq!(vectored, if len >= 16 { 2 } else { 0 }, "len {len}");
        }
    }
}

/// The trace is the diagonal's sum, on the factor the sum of squares.
#[test]
fn the_trace_is_the_sum_of_the_variances() {
    let mut rng = Rng(9);
    for k in 1..=4usize {
        let l = factor(&mut rng, k);
        let p = product(&l, k);
        let want: f64 = (0..k).map(|i| p[i * k + i]).sum();
        assert!((trace_of::<true>(&l, k) - want).abs() < 1e-12 * want);
        assert!((trace_of::<false>(&p, k) - want).abs() < 1e-12 * want);
    }
}

/// A slot is sized where its variance is not 0: the diagonal entry, or on the
/// factor any entry of `L`'s column from the diagonal down.
#[test]
fn a_slot_is_sized_by_the_entries_of_its_variance() {
    for k in 1..=4usize {
        for r in 0..k {
            for c in 0..k {
                let mut p = vec![0.0; k * k];
                p[r * k + c] = -2.0;
                for i in 0..k {
                    assert_eq!(
                        sized_in::<false>(&p, k, i),
                        r == i && c == i,
                        "{k} ({r},{c}) {i}"
                    );
                    assert_eq!(
                        sized_in::<true>(&p, k, i),
                        c == i && r >= i,
                        "{k} ({r},{c}) {i}"
                    );
                }
            }
        }
    }
}

/// The diagonal of `P` in current coordinates, `T P Tᵀ` with `u₀ = x₀ + Σ cᵢ xᵢ`
/// and `uᵢ = aᵢ xᵢ`; on the factor its square root.
#[test]
fn the_current_diagonal_is_that_of_t_p_tt() {
    let mut rng = Rng(21);
    for k in 2..=5usize {
        for (standardize, off, centred) in [
            (false, 1, true),
            (true, 1, true),
            (true, 1, false),
            (true, 0, true),
        ] {
            let l = factor(&mut rng, k);
            let p = product(&l, k);
            let a: Vec<f64> = (0..k)
                .map(|i| if i < off { 1.0 } else { 0.5 + i as f64 })
                .collect();
            let c: Vec<f64> = (0..k)
                .map(|i| {
                    if i < off || !centred {
                        0.0
                    } else {
                        rng.next() * 1.5
                    }
                })
                .collect();
            let mut t = vec![0.0; k * k];
            for i in 0..k {
                t[i * k + i] = if standardize { a[i] } else { 1.0 };
            }
            if standardize && off == 1 {
                t[0] = 1.0;
                t[1..k].copy_from_slice(&c[1..k]);
            }
            let cur = mul(&mul(&t, &p, k), &transpose(&t, k), k);
            let want: Vec<f64> = (0..k).map(|i| cur[i * k + i]).collect();
            let what = format!("k {k} std {standardize} off {off} centred {centred}");
            let mut got = vec![0.0; k];
            current_diag_of::<false>(&p, &a, &c, off, standardize, &mut got);
            assert_near(&got, &want, &what);
            current_diag_of::<true>(&l, &a, &c, off, standardize, &mut got);
            let squared: Vec<f64> = got.iter().map(|v| v * v).collect();
            assert_near(&squared, &want, &format!("factor {what}"));
        }
    }
}

/// `P <- M P Mᵀ`, `M = diag(phi) + e₀ gᵀ`, on the covariance and its factor.
#[test]
fn the_transition_is_m_p_mt() {
    let mut rng = Rng(33);
    for k in 1..=5usize {
        for coupled in [false, true] {
            let l = factor(&mut rng, k);
            let p = product(&l, k);
            let phi: Vec<f64> = (0..k).map(|_| 0.8 + rng.next() * 0.3).collect();
            let g: Vec<f64> = (0..k)
                .map(|i| if i == 0 { 0.0 } else { rng.next() })
                .collect();
            let mut m = vec![0.0; k * k];
            for i in 0..k {
                m[i * k + i] = phi[i];
            }
            if coupled {
                for j in 1..k {
                    m[j] += g[j];
                }
            }
            let want = mul(&mul(&m, &p, k), &transpose(&m, k), k);
            let g = coupled.then_some(&g[..]);
            let mut got = p.clone();
            transit_cov::<false>(&mut got, &phi, g, &mut vec![0.0; k]);
            assert_near(&got, &want, &format!("k {k} coupled {coupled}"));
            let mut got = l.clone();
            transit_cov::<true>(&mut got, &phi, g, &mut vec![0.0; k]);
            assert_near(
                &product(&got, k),
                &want,
                &format!("factor k {k} coupled {coupled}"),
            );
        }
    }
}

fn cfg(standardize: bool, intercept: bool) -> KalmanCfg {
    KalmanCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: intercept,
        decay: Decay::Halflife(200.0),
        half_life: vec![],
        q: Some(vec![0.3; 3 + usize::from(intercept)]),
        obs_var: Some(1.0),
        p0: 10.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    }
}

/// The process noise on the factor is the covariance form's, slot by slot:
/// the same `P` after, at every slot's size, standardized or not, with the
/// intercept open or not, whether the sizes before are given or read.
#[test]
fn the_factors_process_noise_is_the_covariance_forms() {
    let mut rng = Rng(57);
    for standardize in [false, true] {
        for intercept in [false, true] {
            for open in [false, true] {
                if open && !intercept {
                    continue;
                }
                for empty in 0..4usize {
                    for given in [false, true] {
                        let mut dense = Kalman::new(cfg(standardize, intercept)).unwrap();
                        let k = dense.cfg.k_total();
                        if empty >= k {
                            continue;
                        }
                        let off = usize::from(intercept);
                        let mut l = factor(&mut rng, k);
                        // Slot `empty` (none for 3 of the slots) has no variance.
                        if empty > 0 {
                            for r in 0..k {
                                l[r * k + empty] = 0.0;
                            }
                        }
                        if open {
                            for r in 0..k {
                                l[r * k] = 0.0;
                            }
                        }
                        let p = product(&l, k);
                        for i in off..k {
                            dense.map_a[i] = 0.4 + i as f64;
                            dense.map_c[i] = rng.next();
                        }
                        let sized: Vec<bool> = (0..k).map(|i| p[i * k + i] != 0.0).collect();
                        let mut square = dense
                            .clone()
                            .with_covariance_form(CovarianceForm::SquareRoot)
                            .unwrap();
                        dense.p[0] = p;
                        square.p[0] = l;
                        dense.add_process_noise::<false>(0, 1.7, 2.0, open, &sized);
                        if given {
                            square.add_process_noise::<true>(0, 1.7, 2.0, open, &sized);
                        } else {
                            square.factor_noise(0, 1.7, 2.0, open, None);
                        }
                        assert_near(
                            &product(&square.p[0], k),
                            &dense.p[0],
                            &format!(
                                "std {standardize} int {intercept} open {open} empty {empty} {given}"
                            ),
                        );
                    }
                }
            }
        }
    }
}

/// A spec's form changes only a covariance that has taken no row, its
/// diagonal becoming its roots and back its squares; the square root refuses
/// the nonlinear filters and a smoother, which read `P` itself.
#[test]
fn the_form_converts_a_fresh_covariance_only() {
    let mut start = cfg(false, true);
    start.p0 = 9.0;
    start.calibrated_noise = false;
    let fresh = Kalman::new(start.clone()).unwrap();
    let diag = |m: &Kalman| -> Vec<f64> { (0..4).map(|i| m.p[0][i * 4 + i]).collect() };
    let square = fresh
        .clone()
        .with_covariance_form(CovarianceForm::SquareRoot)
        .unwrap();
    assert_eq!(diag(&fresh), [9.0; 4]);
    assert_eq!(diag(&square), [3.0; 4]);
    // The same form again changes nothing, and the way back squares.
    let again = square
        .clone()
        .with_covariance_form(CovarianceForm::SquareRoot)
        .unwrap();
    assert_eq!(diag(&again), [3.0; 4]);
    let back = square
        .with_covariance_form(CovarianceForm::Covariance)
        .unwrap();
    assert_eq!(diag(&back), [9.0; 4]);
    assert_eq!(diag(&back), diag(&fresh));

    let mut taken = fresh.clone();
    taken.p[0][1] = 0.5;
    assert!(
        taken
            .with_covariance_form(CovarianceForm::SquareRoot)
            .is_err()
    );
    let mut taken = fresh.clone();
    taken.p[0][5] = -1.0;
    assert!(
        taken
            .with_covariance_form(CovarianceForm::SquareRoot)
            .is_err()
    );

    let smoothed = fresh.clone().with_smoother(3, false).unwrap();
    let err = smoothed
        .clone()
        .with_covariance_form(CovarianceForm::SquareRoot)
        .unwrap_err();
    assert!(err.contains("cannot carry smooth_lag"), "{err}");
    assert!(
        smoothed
            .with_covariance_form(CovarianceForm::Covariance)
            .is_ok()
    );

    let mut nonlinear = cfg(false, true);
    nonlinear.obs = KalmanObs {
        family: crate::kalman::KalmanFamily::Poisson,
        link: crate::kalman::KalmanLink::Log,
        filter: crate::kalman::KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    nonlinear.obs_var = None;
    nonlinear.calibrated_noise = false;
    let nonlinear = Kalman::new(nonlinear).unwrap();
    let err = nonlinear
        .clone()
        .with_covariance_form(CovarianceForm::SquareRoot)
        .unwrap_err();
    assert!(err.contains("applies only to filter=\"linear\""), "{err}");
    assert!(
        nonlinear
            .with_covariance_form(CovarianceForm::Covariance)
            .is_ok()
    );
}
