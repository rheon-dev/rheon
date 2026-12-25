//! The coefficient prior and the innovation diagnostics against their
//! definitions: `loglik = −½(ln 2π + ln S + ν²/S)`, `mahal = |ν|/√S`, a prior
//! slope held as `c x` until its slot is sized and then as `b = c s` with
//! `b₀ += c m`, and `S` in the target's squared units in every noise mode.

use super::*;
use crate::kalman::{CovarianceForm, Decay, KalmanFamily, KalmanFilter, KalmanLink, KalmanObs};

fn cfg() -> KalmanCfg {
    KalmanCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: vec![40.0],
        q: None,
        obs_var: None,
        p0: 4.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: false,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    }
}

#[test]
fn the_emitted_width_counts_each_diagnostic_once_a_target() {
    for (loglik, mahal) in [(false, false), (true, false), (false, true), (true, true)] {
        let c = KalmanCfg {
            emit_loglik: loglik,
            emit_mahal: mahal,
            ..cfg()
        };
        assert_eq!(c.emits_innovation(), loglik || mahal);
        assert_eq!(
            c.extra_width(),
            2 * (usize::from(loglik) + usize::from(mahal))
        );
    }
}

/// The starting coefficients: the prior's in the filter's own coordinates, the
/// diffuse intercept at 0, a standardized slope at 0 until it is sized, and
/// the intercept of a link not defined at 0 at 1.
#[test]
fn the_start_takes_the_prior_in_the_coordinates_it_is_given_in() {
    let prior = vec![vec![1.5, 2.0, -3.0], vec![-0.5, 0.25, 4.0]];
    let with = |c: KalmanCfg| {
        initial_beta(&KalmanCfg {
            coef_prior: Some(prior.clone()),
            ..c
        })
    };
    // Unstandardized: the prior itself; under a diffuse intercept, its slopes.
    assert_eq!(
        with(KalmanCfg {
            obs_var: Some(1.0),
            ..cfg()
        }),
        prior
    );
    assert_eq!(
        with(cfg()),
        vec![vec![0.0, 2.0, -3.0], vec![0.0, 0.25, 4.0]]
    );
    let legacy = KalmanCfg {
        noise_units: false,
        ..cfg()
    };
    assert_eq!(with(legacy), prior);
    let through_origin = KalmanCfg {
        fit_intercept: false,
        ..cfg()
    };
    let two = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    assert_eq!(
        initial_beta(&KalmanCfg {
            coef_prior: Some(two.clone()),
            ..through_origin
        }),
        two
    );
    // Standardized: the slopes wait; the intercept takes its prior unless
    // diffuse.
    let std = KalmanCfg {
        standardize: true,
        ..cfg()
    };
    assert_eq!(with(std.clone()), vec![vec![0.0; 3]; 2]);
    assert_eq!(
        with(KalmanCfg {
            obs_var: Some(1.0),
            ..std
        }),
        vec![vec![1.5, 0.0, 0.0], vec![-0.5, 0.0, 0.0]]
    );
    // Without a prior: zero, but 1 for the intercept of the inverse link.
    assert_eq!(initial_beta(&cfg()), vec![vec![0.0; 3]; 2]);
    let inverse = KalmanCfg {
        obs: KalmanObs {
            family: KalmanFamily::Gamma,
            link: KalmanLink::Inverse,
            filter: KalmanFilter::Ekf,
            ..KalmanObs::default()
        },
        ..cfg()
    };
    assert_eq!(initial_beta(&inverse), vec![vec![1.0, 0.0, 0.0]; 2]);
    let no_intercept = KalmanCfg {
        fit_intercept: false,
        ..inverse
    };
    assert_eq!(initial_beta(&no_intercept), vec![vec![0.0; 2]; 2]);
}

/// `loglik` and `mahal` of an innovation `ν` with variance `S`, `ν²` past
/// the doubles read through `ν/√S`, and nothing without a positive finite `S`.
#[test]
fn the_innovation_is_the_gaussian_of_its_variance() {
    let two_pi = 2.0 * std::f64::consts::PI;
    for (nu, s) in [(0.0, 1.0), (3.0, 4.0), (-0.5, 0.01), (1e3, 7.5)] {
        let (ll, mh) = gaussian_innovation(nu, s);
        let want = -0.5 * (two_pi.ln() + f64::ln(s) + nu * nu / s);
        assert!(
            (ll - want).abs() <= 1e-12 * want.abs(),
            "{nu} {s}: {ll} {want}"
        );
        assert!(
            (mh - f64::abs(nu) / f64::sqrt(s)).abs() <= 1e-12 * mh,
            "{nu} {s}"
        );
    }
    let (ll, mh) = gaussian_innovation(1e200, 1e300);
    assert!((ll / -0.5e100 - 1.0).abs() < 1e-12, "{ll}");
    assert!((mh / 1e50 - 1.0).abs() < 1e-12, "{mh}");
    for (nu, s) in [
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, f64::NAN),
        (1.0, f64::INFINITY),
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
    ] {
        let (ll, mh) = gaussian_innovation(nu, s);
        assert!(ll.is_nan() && mh.is_nan(), "{nu} {s}");
    }
}

fn filter(c: KalmanCfg) -> Kalman {
    let mut m = Kalman::new(c).unwrap();
    m.anchor_hi = vec![0.0, 10.0, -3.0];
    m.anchor_lo = vec![0.0, 0.5, 0.25];
    m.anchor_scale = vec![1.0, 4.0, 0.5];
    m
}

fn with_prior(share_p: bool, fit_intercept: bool) -> KalmanCfg {
    let k = 2 + usize::from(fit_intercept);
    KalmanCfg {
        standardize: true,
        share_p,
        fit_intercept,
        coef_prior: Some(
            [[1.5, 2.0, -3.0], [-0.5, 0.25, 4.0]]
                .iter()
                .map(|p| p[..k].to_vec())
                .collect(),
        ),
        ..cfg()
    }
}

/// A slope sized at `(m, s)` takes `b = c s` and moves `c m` into the
/// intercept, so that `b₀ + b (x − m)/s` is `c x` as before; every target of
/// the covariance takes its own prior.
#[test]
fn a_sized_slot_takes_the_prior_into_the_anchors_coordinates() {
    for share_p in [false, true] {
        let mut m = filter(with_prior(share_p, true));
        let before = m.beta.clone();
        assert!(
            !m.seed_standardized_slot_prior(0, 0, 1, false),
            "the intercept"
        );
        assert_eq!(m.beta, before);
        assert!(m.seed_standardized_slot_prior(0, 1, 1, false));
        let targets: &[usize] = if share_p { &[0, 1] } else { &[0] };
        for (j, c) in [2.0, 0.25].into_iter().enumerate() {
            if targets.contains(&j) {
                assert_eq!(m.beta[j][1], c * 4.0, "target {j}");
                assert_eq!(m.beta[j][0], before[j][0] + c * 10.5, "target {j}");
            } else {
                assert_eq!(m.beta[j], before[j], "another covariance's target");
            }
        }
    }
    // No intercept: the slope alone, the second slot.
    let mut m = filter(with_prior(false, false));
    assert!(m.seed_standardized_slot_prior(1, 1, 0, false));
    assert_eq!(m.beta[1], [0.0, 0.25 * 4.0]);
    // A product past the doubles is not taken, nor is a shift.
    let mut m = filter(with_prior(false, true));
    m.anchor_scale[2] = f64::INFINITY;
    let before = m.beta.clone();
    assert!(!m.seed_standardized_slot_prior(0, 2, 1, false));
    assert_eq!(m.beta, before);
    m.anchor_scale[2] = 0.5;
    m.anchor_hi[2] = f64::INFINITY;
    assert!(m.seed_standardized_slot_prior(0, 2, 1, false));
    assert_eq!(m.beta[0][2], -1.5);
    assert_eq!(m.beta[0][0], before[0][0]);
    // No prior, nothing to take.
    let mut m = filter(cfg());
    assert!(!m.seed_standardized_slot_prior(0, 1, 1, false));
}

/// The prior's slopes not yet in the coordinates read as `Σ c x` on the raw
/// features, a sized slot being one whose variance (or factor column) is not
/// 0; `zb` adds them to `z' b`.
#[test]
fn unsized_prior_slopes_read_on_the_raw_features() {
    let x = [7.0, -2.0];
    for fit_intercept in [true, false] {
        for sized in [
            [false; 3],
            [true, false, false],
            [false, true, false],
            [true; 3],
        ] {
            let m = filter(with_prior(false, fit_intercept));
            let off = usize::from(fit_intercept);
            let prior = m.cfg.coef_prior.clone().unwrap();
            for factor in [false, true] {
                let k = m.cfg.k_total();
                let mut p = vec![0.0; k * k];
                for i in off..k {
                    if sized[i] {
                        p[if factor { (k - 1) * k + i } else { i * k + i }] = 1.0;
                    }
                }
                let want: f64 = (off..k)
                    .filter(|&i| !sized[i])
                    .map(|i| prior[1][i] * x[i - off])
                    .sum();
                let got = if factor {
                    m.prior_offset::<true>(1, &p, &x)
                } else {
                    m.prior_offset::<false>(1, &p, &x)
                };
                assert_eq!(got, want, "{fit_intercept} {sized:?} {factor}");
                let mut held = m.clone();
                if factor {
                    held = held
                        .with_covariance_form(CovarianceForm::SquareRoot)
                        .unwrap();
                }
                held.p[1] = p.clone();
                assert_eq!(held.prior_offset_now(1, &x), want, "now {sized:?} {factor}");
            }
        }
    }
    // Off without standardize or a prior.
    let mut m = filter(with_prior(false, true));
    m.cfg.standardize = false;
    assert_eq!(m.prior_offset::<false>(0, &[0.0; 9], &x), 0.0);
    assert_eq!(m.prior_offset_now(0, &x), 0.0);
    let m = filter(cfg());
    assert_eq!(m.prior_offset_now(0, &x), 0.0);
}

#[test]
fn a_share_reads_the_offset_of_the_shared_covariance() {
    let mut m = filter(with_prior(true, true));
    m.p[0] = vec![0.0; 9];
    let x = [7.0, -2.0];
    assert_eq!(m.prior_offset_now(1, &x), 0.25 * 7.0 + 4.0 * -2.0);
}

/// After the prior moves into the coordinates, `zb` is `z' b` plus what is
/// still unsized.
#[test]
fn zb_is_the_coordinates_and_the_unsized_prior() {
    for share_p in [false, true] {
        let mut m = filter(with_prior(share_p, true));
        m.zbuf = vec![1.0, 7.0, -2.0];
        m.zs = vec![1.0, 0.5, -1.5];
        m.zb = vec![100.0; 2];
        m.beta = vec![vec![1.0, 2.0, 3.0], vec![-1.0, 4.0, 5.0]];
        // Slot 1 sized, slot 2 not.
        for p in &mut m.p {
            *p = vec![0.0; 9];
            p[4] = 1.0;
        }
        m.refresh_zb_for_cov(0);
        let dot = |b: &[f64]| -> f64 { m.zs.iter().zip(b).map(|(z, b)| z * b).sum() };
        assert_eq!(m.zb[0], dot(&m.beta[0]) + -3.0 * -2.0);
        let other = if share_p {
            dot(&m.beta[1]) + 4.0 * -2.0
        } else {
            100.0
        };
        assert_eq!(m.zb[1], other, "share {share_p}");
    }
}

/// `S` in the target's squared units: the noise's `s` with `obs_var`; `σ² s`
/// in units of the noise; `σ² (z'Pz/σ̄² + 1/w)` under `share_p`; `s` else;
/// nothing before the target has a noise.
#[test]
fn the_innovation_variance_is_in_the_targets_units() {
    let (zpz, s_inn, w, shared) = (3.0, 5.0, 2.0, 4.0);
    let mut m = filter(cfg());
    m.sig2 = vec![0.25, f64::INFINITY];
    let read = |m: &Kalman, j| m.innovation_s_abs(j, zpz, s_inn, w, shared);
    assert_eq!(read(&m, 0), 0.25 * s_inn);
    assert!(read(&m, 1).is_nan());
    m.sig2 = vec![0.25, 0.0];
    assert!(read(&m, 1).is_nan());
    m.cfg.obs_var = Some(1.0);
    assert_eq!(read(&m, 1), s_inn, "a given noise is in s already");
    m.cfg.obs_var = None;
    m.cfg.noise_units = false;
    assert_eq!(read(&m, 0), s_inn);
    m.cfg.share_p = true;
    assert_eq!(read(&m, 0), 0.25 * (zpz / shared + 1.0 / w));
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(m.innovation_s_abs(0, zpz, s_inn, w, bad).is_nan(), "{bad}");
    }
}

/// `loglik` for every target, then `mahal`, each in the block asked for.
#[test]
fn the_diagnostics_are_laid_out_loglik_then_mahal() {
    for (loglik, mahal) in [(true, false), (false, true), (true, true)] {
        let mut m = filter(KalmanCfg {
            emit_loglik: loglik,
            emit_mahal: mahal,
            obs_var: Some(1.0),
            ..cfg()
        });
        m.sig2 = vec![1.0; 2];
        let width = m.cfg.extra_width();
        let mut out = vec![f64::NAN; width];
        m.record_innovation(1, 0.0, 4.0, 3.0, 1.0, 1.0, &mut out);
        let (ll, mh) = gaussian_innovation(3.0, 4.0);
        let mut want = vec![f64::NAN; width];
        let mut at = 0;
        if loglik {
            want[1] = ll;
            at = 2;
        }
        if mahal {
            want[at + 1] = mh;
        }
        for (g, w) in out.iter().zip(&want) {
            assert!(
                g.to_bits() == w.to_bits(),
                "{loglik} {mahal}: {out:?} {want:?}"
            );
        }
    }
}

/// A row scored without learning reads what `step` would emit for it, and no
/// diagnostic on a row of weight 0, without a usable feature or target, or
/// where none is asked for.
#[test]
fn a_scored_row_reads_the_steps_diagnostics() {
    let c = KalmanCfg {
        emit_loglik: true,
        emit_mahal: true,
        obs_var: Some(0.5),
        ..cfg()
    };
    let mut m = Kalman::new(c.clone()).unwrap();
    for i in 0..20 {
        let x = [f64::from(i % 5), f64::from(i % 3) - 1.0];
        m.step(&x, &[Some(f64::from(i) * 0.1), Some(1.0 - x[0])], 1.0, 1.0);
    }
    let (x, y) = ([1.5, -0.5], [Some(2.0), Some(-1.0)]);
    let values = |s: &Step| match &s.extra {
        Some(Extra::Kalman { values }) => values.clone(),
        other => panic!("{other:?}"),
    };
    let read = m.predict_with_weight(&x, &y, 1.0, 2.0);
    let step = m.clone().step(&x, &y, 1.0, 2.0);
    assert!(values(&read).iter().all(|v| v.is_finite()));
    assert_eq!(values(&read), values(&step));
    assert_eq!(read.pred, step.pred);
    let one = m.predict_with_weight(&x, &[None, Some(-1.0)], 1.0, 2.0);
    assert!(values(&one)[1].is_finite() && values(&one)[0].is_nan());
    for (x, y, w) in [
        (x, y, 0.0),
        (x, y, -1.0),
        (x, y, f64::NAN),
        ([f64::NAN, 1.0], y, 1.0),
        (x, [None, None], 1.0),
        (x, [Some(f64::NAN), None], 1.0),
    ] {
        let read = m.predict_with_weight(&x, &y, 1.0, w);
        assert!(values(&read).iter().all(|v| v.is_nan()), "{x:?} {y:?} {w}");
    }
    let quiet = Kalman::new(KalmanCfg {
        emit_loglik: false,
        emit_mahal: false,
        ..c
    })
    .unwrap();
    assert_eq!(quiet.predict_with_weight(&x, &y, 1.0, 1.0).extra, None);
}

/// The state is copied only for a row that will carry a diagnostic: one is
/// asked for, the features and a target are usable and the weight is above 0.
#[test]
fn only_a_row_that_carries_a_diagnostic_copies_the_state() {
    let loud = KalmanCfg {
        emit_loglik: true,
        obs_var: Some(0.5),
        ..cfg()
    };
    let quiet = KalmanCfg {
        emit_loglik: false,
        ..loud.clone()
    };
    let copies = || SCORING_COPIES.with(std::cell::Cell::get);
    let taken = |c: &KalmanCfg, x: [f64; 2], y: [Option<f64>; 2], w: f64| {
        let mut m = Kalman::new(c.clone()).unwrap();
        m.step(&[1.0, 2.0], &[Some(1.0), Some(2.0)], 0.0, 1.0);
        let before = copies();
        m.predict_with_weight(&x, &y, 1.0, w);
        copies() - before
    };
    let (x, y) = ([0.5, 1.0], [Some(1.0), None]);
    assert_eq!(taken(&loud, x, y, 1.0), 1);
    assert_eq!(taken(&quiet, x, y, 1.0), 0, "none asked for");
    assert_eq!(taken(&loud, [f64::NAN, 1.0], y, 1.0), 0, "no features");
    assert_eq!(taken(&loud, x, [None, None], 1.0), 0, "no target");
    assert_eq!(taken(&loud, x, y, 0.0), 0, "weight 0");
}
