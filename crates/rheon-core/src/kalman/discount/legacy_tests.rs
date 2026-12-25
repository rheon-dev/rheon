//! A state saved before the discount form, with its ageing held pending in
//! `elapsed`, loads to what the current filter would have reached: it ran the
//! transition on each null row and held only the covariance's ageing.

use super::*;
use crate::kalman::{
    CovarianceForm, Decay, KalmanCfg, KalmanFamily, KalmanFilter, KalmanLink, KalmanObs,
};
use crate::model::OnlineModel;

#[derive(Debug, Clone)]
struct Setup {
    intercept: bool,
    standardize: bool,
    share_p: bool,
    half: Vec<f64>,
    revert: Vec<f64>,
    q: Option<f64>,
    obs_var: Option<f64>,
    poisson: bool,
    form: CovarianceForm,
}

fn cfg(s: &Setup) -> KalmanCfg {
    let k = 2 + usize::from(s.intercept);
    let per_slot = |v: &[f64]| {
        if v.len() > 1 {
            v[..k].to_vec()
        } else {
            v.to_vec()
        }
    };
    KalmanCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: s.intercept,
        decay: Decay::Halflife(200.0),
        half_life: if s.q.is_some() {
            Vec::new()
        } else {
            per_slot(&s.half)
        },
        q: s.q.map(|q| vec![q; k]),
        obs_var: s.obs_var,
        p0: 2.0,
        share_p: s.share_p,
        min_weight: 0.0,
        revert_half_life: per_slot(&s.revert),
        standardize: s.standardize,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: if s.poisson {
            KalmanObs {
                family: KalmanFamily::Poisson,
                link: KalmanLink::Log,
                filter: KalmanFilter::Ekf,
                ..KalmanObs::default()
            }
        } else {
            KalmanObs::default()
        },
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    }
}

fn trained(s: &Setup) -> Kalman {
    let mut m = Kalman::new(cfg(s))
        .unwrap()
        .with_covariance_form(s.form)
        .unwrap();
    let mut state = 7u64;
    let mut unit = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    for i in 0..50 {
        let x = [unit() + 0.4, 2.0 * unit() - 1.0];
        let y0 = (0.3 * x[0]).exp() + 0.5 * unit().abs();
        let y1 = (i % 5 != 4).then(|| 1.0 + x[1].abs() + 0.2 * unit().abs());
        let y = if s.poisson {
            [Some(y0.round()), y1.map(f64::round)]
        } else {
            [Some(y0), y1]
        };
        m.step(&x, &y, if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    m
}

/// What the build before the discount form held after `d` of null rows: the
/// coefficients and `P` through `Phi(d)`, the ageing pending.
fn as_saved_before(m: &Kalman, d: f64) -> Kalman {
    let mut legacy = m.clone();
    if legacy.cfg.reverts() {
        legacy.ensure_buffers();
        let k = legacy.cfg.k_total();
        let phi: Vec<f64> = (0..k).map(|i| legacy.cfg.phi(i, d)).collect();
        let mut g = vec![0.0; k];
        let coupled = legacy.coupling(&phi, &legacy.map_c, &legacy.live, &mut g);
        let g = coupled.then_some(&g[..]);
        for b in &mut legacy.beta {
            crate::kalman::transit(b, &phi, g);
        }
        let factor = legacy.factor();
        for p in &mut legacy.p {
            if factor {
                forms::transit_cov::<true>(p, &phi, g, &mut vec![0.0; k]);
            } else {
                forms::transit_cov::<false>(p, &phi, g, &mut vec![0.0; k]);
            }
        }
    }
    legacy
}

fn setups() -> Vec<Setup> {
    let inf = f64::INFINITY;
    let mut out = Vec::new();
    let reverts = [
        vec![inf],
        vec![30.0],
        vec![30.0, 15.0, 60.0],
        vec![inf, 15.0, 60.0],
        vec![15.0, 30.0, inf],
    ];
    let halves = [vec![20.0], vec![20.0, inf, 40.0], vec![20.0, 35.0, 50.0]];
    for revert in &reverts {
        for half in &halves {
            for (intercept, standardize) in [(true, false), (true, true), (false, false)] {
                for (share_p, obs_var) in [(false, None), (true, Some(1.0))] {
                    for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
                        out.push(Setup {
                            intercept,
                            standardize,
                            share_p,
                            half: half.clone(),
                            revert: revert.clone(),
                            q: None,
                            obs_var,
                            poisson: false,
                            form,
                        });
                    }
                }
            }
        }
        for (intercept, standardize) in [(true, true), (false, false)] {
            for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
                out.push(Setup {
                    intercept,
                    standardize,
                    share_p: false,
                    half: vec![20.0],
                    revert: revert.clone(),
                    q: Some(0.01),
                    obs_var: None,
                    poisson: false,
                    form,
                });
            }
            out.push(Setup {
                intercept,
                standardize,
                share_p: false,
                half: vec![20.0],
                revert: revert.clone(),
                q: Some(0.01),
                obs_var: None,
                poisson: true,
                form: CovarianceForm::Covariance,
            });
        }
    }
    out
}

fn near(got: &[f64], want: &[f64], what: &str) {
    let size = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (n, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 1e-10 * size, "{what} [{n}]: {g} {w}");
    }
}

#[test]
fn a_state_with_pending_ageing_loads_to_the_current_filters_gap() {
    for s in setups() {
        let base = trained(&s);
        for d in [3.0, 40.0] {
            let what = format!("{s:?} d {d}");
            let mut whole = base.clone();
            whole.step(&[0.0, 0.0], &[None, None], d, 0.0);
            let mut legacy = as_saved_before(&base, d);
            legacy.apply_legacy_elapsed(&vec![d; legacy.p.len()]);
            for (pi, (g, w)) in legacy.p.iter().zip(&whole.p).enumerate() {
                near(g, w, &format!("P{pi} {what}"));
            }
            for (j, (g, w)) in legacy.beta.iter().zip(&whole.beta).enumerate() {
                near(g, w, &format!("b{j} {what}"));
            }
        }
    }
}

/// Nothing pending, a span that is not a number above 0, or a covariance with
/// no size: the state is left as it is, to the bit.
#[test]
fn a_covariance_with_nothing_pending_keeps_its_bits() {
    let s = Setup {
        intercept: true,
        standardize: true,
        share_p: false,
        half: vec![20.0],
        revert: vec![30.0, 15.0, 60.0],
        q: None,
        obs_var: None,
        poisson: false,
        form: CovarianceForm::Covariance,
    };
    let base = trained(&s);
    let bits = |m: &Kalman| -> Vec<u64> { m.p.iter().flatten().map(|v| v.to_bits()).collect() };
    for d in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut m = base.clone();
        m.apply_legacy_elapsed(&[d, d]);
        assert_eq!(bits(&m), bits(&base), "{d}");
        // One target pending beside it: that one ages, the other keeps.
        let mut m = base.clone();
        m.apply_legacy_elapsed(&[d, 4.0]);
        assert_eq!(m.p[0], base.p[0], "{d}");
        assert_ne!(m.p[1], base.p[1], "{d}");
    }
}

/// A state whose spec does not hold up is left as it was saved: loading does
/// not check the spec first, so the ageing does.
#[test]
fn a_state_with_a_refused_spec_is_left_as_saved() {
    let s = Setup {
        intercept: true,
        standardize: false,
        share_p: false,
        half: vec![20.0],
        revert: vec![30.0],
        q: Some(0.01),
        obs_var: None,
        poisson: false,
        form: CovarianceForm::Covariance,
    };
    let base = trained(&s);
    let mut m = base.clone();
    m.cfg.p0 = -1.0;
    m.apply_legacy_elapsed(&[4.0, 4.0]);
    assert_eq!(m.p, base.p);
}

/// A transition too small to undo, its inverse's square past the doubles, is
/// not undone, while the other slot's is.
#[test]
fn a_transition_past_undoing_is_not_undone() {
    let s = Setup {
        intercept: false,
        standardize: false,
        share_p: false,
        half: vec![20.0],
        revert: vec![1.0, 2.0],
        q: None,
        obs_var: Some(1.0),
        poisson: false,
        form: CovarianceForm::Covariance,
    };
    let base = trained(&s);
    let mut m = base.clone();
    m.apply_legacy_elapsed(&[600.0, 600.0]);
    // Slot 0, `Phi = 2^-600`, has `1 / Phi²` past the doubles: not undone,
    // only discounted, so it stays within the cap of 2 over what it shares
    // with slot 1. Slot 1, `Phi = 2^-300`, is undone: `P / Phi²`, past the cap.
    let up = 2f64.powi(300);
    for (before, after) in base.p.iter().zip(&m.p) {
        let shared = before[1] * before[1] / before[3];
        assert!(
            after[0] >= before[0] && after[0] <= (2.0 + shared) * (1.0 + 1e-12),
            "{} from {}",
            after[0],
            before[0]
        );
        for (i, factor) in [(1, up), (2, up), (3, up * up)] {
            let want = before[i] * factor;
            assert!(
                (after[i] - want).abs() <= 1e-12 * want.abs(),
                "[{i}] {} {want}",
                after[i]
            );
        }
    }
}
