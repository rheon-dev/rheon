//! Tests for positive families (`lognormal`, `gamma`, `weibull`) and lattice
//! `resolution` across all `dist_fit` families.

use super::super::*;
use super::{bits, cfg, regime_change_is_never_reported_far_from_the_maximum, uniforms};

fn pos_cfg(
    family: DistFamily,
    decay: Decay,
    floc: Option<f64>,
    resolution: Option<f64>,
) -> DistFitCfg {
    DistFitCfg {
        n_targets: 1,
        family,
        decay,
        min_weight: 0.0,
        quantiles: vec![0.05, 0.5, 0.95],
        es_levels: vec![0.05],
        floc,
        max_state_bytes: None,
        resolution,
    }
}

fn round_to_lattice(y: f64, floc: Option<f64>, h: f64) -> f64 {
    let base = floc.unwrap_or(0.0);
    let k = ((y - base) / h).round();
    let k = if floc.is_some() { k.max(0.0) } else { k };
    base + k * h
}

#[test]
fn lognormal_continuous_matches_longhand_weighted_mle_and_es() {
    for floc in [None, Some(-3.5)] {
        let f = floc.unwrap_or(0.0);
        let decay = Decay::Halflife(60.0);
        let mut m = DistFit::new(pos_cfg(DistFamily::Lognormal, decay, floc, None)).unwrap();
        let us = uniforms(600, 17);
        let mut rows = Vec::new();
        for (i, &u) in us.iter().enumerate() {
            let y = f + lognormal::ppf_offset(u, 0.7, 0.55);
            let d = 0.5 + (i % 4) as f64 * 0.25;
            let w = 0.5 + (i % 5) as f64 * 0.3;
            let out = m.step(&[], &[Some(y)], d, w);
            if i == 0 {
                assert_eq!(m.withheld(0), Some(DistWithheld::DegenerateVariance));
                assert!(out.pred[0].is_nan());
            }
            rows.push((y, d, w));
        }
        // Compare against longhand weighted moments of `ln(y - floc)`.
        let mut den = 0.0;
        let mut num = 0.0;
        let mut sq = 0.0;
        let mut lam_since = 1.0;
        for &(y, d, w) in rows.iter().rev() {
            let om = w * lam_since;
            let lx = libm::log(y - f);
            den += om;
            num += om * lx;
            sq += om * lx * lx;
            lam_since *= decay.portable_factor(d);
        }
        let mu = num / den;
        let s = (sq / den - mu * mu).sqrt();
        let (loc, scale) = m.params(0);
        let got_s = m.lognormal_s(0).expect("lognormal s");
        assert_eq!(loc, f);
        assert!(
            (scale - libm::exp(mu)).abs() < 1e-11 * scale,
            "{scale} vs {}",
            libm::exp(mu)
        );
        assert!((got_s - s).abs() < 1e-11, "{got_s} vs {s}");
        // Predict on a fresh point and check quantile, ES, PIT, log_score.
        let y_probe = f + 2.5;
        let step = m.predict_with(&[], &[Some(y_probe)], 1.0);
        assert_eq!(step.pred[0], f);
        assert!((step.pred[1] - scale).abs() < 1e-12);
        assert!((step.pred[2] - got_s).abs() < 1e-12);
        let q05 = f + lognormal::ppf_offset(0.05, mu, s);
        let es05 = f + lognormal::lower_es_offset(0.05, mu, s);
        assert!((step.pred[3] - q05).abs() < 1e-10 * (1.0 + q05.abs()));
        assert!((step.pred[6] - es05).abs() < 1e-10 * (1.0 + es05.abs()));
        assert!(step.pred[6] < step.pred[3]);
        // Zero-weight scoring below `floc`: pit = 0, log_score = NaN + Infinite, state untouched.
        let before = m.clone();
        let mut reasons = Vec::new();
        let mut out = Step::default();
        m.step_reasons_into(&[], &[Some(f - 0.1)], 0.0, 0.0, &mut out, &mut reasons);
        assert_eq!(m, before);
        assert_eq!(out.pred[7], 0.0);
        assert!(out.pred[8].is_nan());
        assert_eq!(reasons, vec![Some(DistWithheld::Infinite)]);
    }
}

#[test]
fn gamma_continuous_matches_weighted_mle_across_shapes() {
    for (a_true, scale_true, floc) in [
        (0.45, 2.0, None),
        (1.0, 3.0, Some(1.5)),
        (8.0, 0.5, Some(-2.0)),
    ] {
        let f = floc.unwrap_or(0.0);
        let decay = Decay::Halflife(f64::INFINITY);
        let mut m = DistFit::new(pos_cfg(DistFamily::Gamma, decay, floc, None)).unwrap();
        let mut sum_w = 0.0;
        let mut sum_x = 0.0;
        let mut sum_lx = 0.0;
        for (i, u) in uniforms(2_000, 29).into_iter().enumerate() {
            let x = gamma::ppf_offset(u, scale_true, a_true);
            let y = f + x;
            let w = 0.5 + (i % 3) as f64 * 0.5;
            m.step(&[], &[Some(y)], 1.0, w);
            sum_w += w;
            sum_x += w * x;
            sum_lx += w * libm::log(x);
        }
        let (loc, scale) = m.params(0);
        let a = m.gamma_a(0).expect("gamma a");
        assert_eq!(loc, f);
        let mean_x = sum_x / sum_w;
        let mean_lx = sum_lx / sum_w;
        // Exact score equation: ln(a) - digamma(a) == ln(mean_x) - mean_lx, scale == mean_x / a.
        let lhs = libm::log(a) - crate::special::digamma(a);
        let rhs = libm::log(mean_x) - mean_lx;
        assert!((lhs - rhs).abs() < 1e-11, "a={a_true}: {lhs} vs {rhs}");
        assert!((scale - mean_x / a).abs() < 1e-11 * scale);
        assert!((a / a_true - 1.0).abs() < 0.08, "a={a} vs {a_true}");
        assert!(
            (scale / scale_true - 1.0).abs() < 0.10,
            "scale={scale} vs {scale_true}"
        );
    }
}

#[test]
fn positive_families_withhold_constant_streams_as_degenerate_or_unstarted() {
    for family in [DistFamily::Lognormal, DistFamily::Gamma] {
        let mut m =
            DistFit::new(pos_cfg(family, Decay::Halflife(f64::INFINITY), None, None)).unwrap();
        for _ in 0..20 {
            m.step(&[], &[Some(5.0)], 1.0, 1.0);
        }
        assert_eq!(
            m.withheld(0),
            Some(DistWithheld::DegenerateVariance),
            "{family:?}"
        );
    }
    let mut mw = DistFit::new(pos_cfg(
        DistFamily::Weibull,
        Decay::Halflife(f64::INFINITY),
        None,
        None,
    ))
    .unwrap();
    for _ in 0..40 {
        mw.step(&[], &[Some(5.0)], 1.0, 1.0);
    }
    assert_eq!(mw.withheld(0), Some(DistWithheld::DegenerateVariance));
}

#[test]
fn weibull_continuous_recovers_parameters_and_passes_regime_change_check() {
    for (c_true, scale_true, floc) in [(0.75, 2.5, None), (2.2, 4.0, Some(-1.5))] {
        let f = floc.unwrap_or(0.0);
        let mut m = DistFit::new(pos_cfg(
            DistFamily::Weibull,
            Decay::Halflife(f64::INFINITY),
            floc,
            None,
        ))
        .unwrap();
        let ln_s = libm::log(scale_true);
        let ln_c = libm::log(c_true);
        for u in uniforms(3_000, 41) {
            let y = f + weibull::ppf_offset(u, ln_s, ln_c);
            m.step(&[], &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(m.withheld(0), None);
        let (loc, scale) = m.params(0);
        let c = m.weibull_c(0).expect("weibull c");
        assert_eq!(loc, f);
        assert!(
            (scale / scale_true - 1.0).abs() < 0.05,
            "{scale} vs {scale_true}"
        );
        assert!((c / c_true - 1.0).abs() < 0.06, "{c} vs {c_true}");
        // Zero-weight row leaves state bit-identical.
        let before = m.clone();
        m.step(&[], &[Some(f + 1.0)], 0.0, 0.0);
        assert_eq!(m, before);
        // Zero-weight scoring below `floc`.
        let mut reasons = Vec::new();
        let mut out = Step::default();
        m.step_reasons_into(&[], &[Some(f - 0.5)], 0.0, 0.0, &mut out, &mut reasons);
        assert_eq!(m, before);
        assert_eq!(out.pred[7], 0.0);
        assert!(out.pred[8].is_nan());
        assert_eq!(reasons, vec![Some(DistWithheld::Infinite)]);
    }
    // Regime change under decay checked with `Fit2::exact_decrement`.
    let before = (libm::log(2.0), libm::log(1.5));
    let after = (libm::log(8.0), libm::log(2.5));
    regime_change_is_never_reported_far_from_the_maximum(
        pos_cfg(DistFamily::Weibull, Decay::Halflife(500.0), None, None),
        |u, late| {
            let (ls, lc) = if late { after } else { before };
            weibull::ppf_offset(u, ls, lc)
        },
        |m, rows| m.fit2[0].exact_decrement(&weibull::WeibullCont { floc: 0.0 }, rows, None),
    );
}

#[test]
fn bad_resolution_values_are_refused() {
    for bad in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = DistFit::new(DistFitCfg {
            resolution: Some(bad),
            ..cfg()
        })
        .unwrap_err();
        assert!(err.contains("resolution"), "{bad}: {err}");
    }
}

#[test]
fn lattice_resolution_recovers_normal_and_matches_exact_interval_scores() {
    let h = 1.0;
    let mut m = DistFit::new(pos_cfg(
        DistFamily::Normal,
        Decay::Halflife(f64::INFINITY),
        None,
        Some(h),
    ))
    .unwrap();
    let mut rows = Vec::new();
    for u in uniforms(2_500, 53) {
        let y_cont = 3.0 + 1.5 * crate::special::ndtri(u);
        let y = round_to_lattice(y_cont, None, h);
        m.step(&[], &[Some(y)], 1.0, 1.0);
        rows.push((y, 1.0));
    }
    assert_eq!(m.withheld(0), None);
    let (loc, scale) = m.params(0);
    assert!((loc - 3.0).abs() < 0.08, "loc {loc}");
    assert!((scale - 1.5).abs() < 0.08, "scale {scale}");
    let (dec, bound) = m.fit2[0]
        .exact_decrement(&lattice::NormalLattice { h }, &rows, None)
        .expect("exact decrement");
    assert!(dec < 2.0 * bound, "dec {dec} vs {bound}");
    // Verify mid-PIT, interval log_score, and continuous quantile/ES on probe row.
    let y_probe = 4.0;
    let out = m.predict_with(&[], &[Some(y_probe)], 1.0);
    let za = (y_probe - 0.5 * h - loc) / scale;
    let zb = (y_probe + 0.5 * h - loc) / scale;
    let fa = crate::special::norm_cdf(za);
    let fb = crate::special::norm_cdf(zb);
    let want_pit = 0.5 * (fa + fb);
    let want_ll = libm::log(fb - fa);
    assert!(
        (out.pred[6] - want_pit).abs() < 1e-12,
        "{} vs {want_pit}",
        out.pred[6]
    );
    assert!(
        (out.pred[7] - want_ll).abs() < 1e-12,
        "{} vs {want_ll}",
        out.pred[7]
    );
    // Quantiles remain on the continuous scale.
    let want_q50 = loc;
    assert!((out.pred[3] - want_q50).abs() < 1e-12);
}

#[test]
fn lattice_resolution_handles_positive_families_with_mass_at_floc() {
    let h = 0.5;
    // Lognormal with floc = 0.0 and substantial rounding mass at y == 0.0.
    {
        let mut m = DistFit::new(pos_cfg(
            DistFamily::Lognormal,
            Decay::Halflife(f64::INFINITY),
            None,
            Some(h),
        ))
        .unwrap();
        let mut zeros = 0usize;
        let mut rows = Vec::new();
        for u in uniforms(2_500, 61) {
            let y_cont = lognormal::ppf_offset(u, 0.2, 0.8);
            let y = round_to_lattice(y_cont, Some(0.0), h);
            if y == 0.0 {
                zeros += 1;
            }
            m.step(&[], &[Some(y)], 1.0, 1.0);
            rows.push((y, 1.0));
        }
        assert!(zeros > 50, "expected zeros at floc, got {zeros}");
        assert_eq!(m.withheld(0), None);
        let (loc, scale) = m.params(0);
        let s = m.lognormal_s(0).expect("s");
        assert_eq!(loc, 0.0);
        assert!((scale / libm::exp(0.2) - 1.0).abs() < 0.08, "scale {scale}");
        assert!((s / 0.8 - 1.0).abs() < 0.08, "s {s}");
        // Probe at y == floc: pit == 0.5 * F(h/2), log_score == ln F(h/2) finite!
        let out0 = m.predict_with(&[], &[Some(0.0)], 1.0);
        let (f_half, _) = lognormal::cdf_sf(0.5 * h, libm::log(scale), s);
        assert!((out0.pred[7] - 0.5 * f_half).abs() < 1e-12);
        assert!((out0.pred[8] - libm::log(f_half)).abs() < 1e-12);
        let (dec, bound) = m.fit2[0]
            .exact_decrement(&lognormal::LognormalLattice { floc: 0.0, h }, &rows, None)
            .expect("dec");
        assert!(dec < 2.0 * bound, "lognormal lattice dec {dec} vs {bound}");
    }
    // Gamma with floc = 1.0 and mass at y == 1.0.
    {
        let floc = 1.0;
        let mut m = DistFit::new(pos_cfg(
            DistFamily::Gamma,
            Decay::Halflife(f64::INFINITY),
            Some(floc),
            Some(h),
        ))
        .unwrap();
        let mut at_floc = 0usize;
        let mut rows = Vec::new();
        for u in uniforms(2_500, 67) {
            let y_cont = floc + gamma::ppf_offset(u, 1.2, 1.4);
            let y = round_to_lattice(y_cont, Some(floc), h);
            if y == floc {
                at_floc += 1;
            }
            m.step(&[], &[Some(y)], 1.0, 1.0);
            rows.push((y, 1.0));
        }
        assert!(at_floc > 50, "expected mass at floc, got {at_floc}");
        assert_eq!(m.withheld(0), None);
        let (loc, scale) = m.params(0);
        let a = m.gamma_a(0).expect("a");
        assert_eq!(loc, floc);
        assert!((scale / 1.2 - 1.0).abs() < 0.12, "scale {scale}");
        assert!((a / 1.4 - 1.0).abs() < 0.12, "a {a}");
        let out0 = m.predict_with(&[], &[Some(floc)], 1.0);
        let (f_half, _) = gamma::cdf_sf(0.5 * h, scale, a);
        assert!((out0.pred[7] - 0.5 * f_half).abs() < 1e-12);
        assert!((out0.pred[8] - libm::log(f_half)).abs() < 1e-11);
        let (dec, bound) = m.fit2[0]
            .exact_decrement(&gamma::GammaLattice { floc, h }, &rows, Some(floc))
            .expect("dec");
        assert!(dec < 2.0 * bound, "gamma lattice dec {dec} vs {bound}");
    }
    // Weibull with floc = 0.0 and mass at y == 0.0.
    {
        let mut m = DistFit::new(pos_cfg(
            DistFamily::Weibull,
            Decay::Halflife(f64::INFINITY),
            None,
            Some(h),
        ))
        .unwrap();
        let mut zeros = 0usize;
        let mut rows = Vec::new();
        for u in uniforms(2_500, 71) {
            let y_cont = weibull::ppf_offset(u, libm::log(1.8), libm::log(1.3));
            let y = round_to_lattice(y_cont, Some(0.0), h);
            if y == 0.0 {
                zeros += 1;
            }
            m.step(&[], &[Some(y)], 1.0, 1.0);
            rows.push((y, 1.0));
        }
        assert!(zeros > 50, "expected zeros at floc, got {zeros}");
        assert_eq!(m.withheld(0), None);
        let (loc, scale) = m.params(0);
        let c = m.weibull_c(0).expect("c");
        assert_eq!(loc, 0.0);
        assert!((scale / 1.8 - 1.0).abs() < 0.08, "scale {scale}");
        assert!((c / 1.3 - 1.0).abs() < 0.08, "c {c}");
        let out0 = m.predict_with(&[], &[Some(0.0)], 1.0);
        let (f_half, _) = weibull::cdf_sf(0.5 * h, libm::log(scale), libm::log(c));
        assert!((out0.pred[7] - 0.5 * f_half).abs() < 1e-12);
        assert!((out0.pred[8] - libm::log(f_half)).abs() < 1e-12);
        let (dec, bound) = m.fit2[0]
            .exact_decrement(&weibull::WeibullLattice { floc: 0.0, h }, &rows, None)
            .expect("dec");
        assert!(dec < 2.0 * bound, "weibull lattice dec {dec} vs {bound}");
    }
}

#[test]
fn lattice_resolution_works_on_heavy_and_skewed_families_including_coarse_t4() {
    super::assert_nig_quadrature();
    // Coarse tick = 2.0 on Student's t(4), scale 1.5, loc 0.5: heavy ties at 0.0!
    {
        let h = 2.0;
        let mut m = DistFit::new(pos_cfg(
            DistFamily::StudentT,
            Decay::Halflife(f64::INFINITY),
            None,
            Some(h),
        ))
        .unwrap();
        for u in uniforms(3_000, 73) {
            let y_cont = 0.5 + 1.5 * student_t::ppf(u, 0.25);
            let y = round_to_lattice(y_cont, None, h);
            m.step(&[], &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(m.withheld(0), None);
        let (loc, scale) = m.params(0);
        let df = m.df(0).expect("df");
        assert!((loc - 0.5).abs() < 0.15, "loc {loc}");
        assert!((scale - 1.5).abs() < 0.20, "scale {scale}");
        assert!((1.0 / df - 0.25).abs() < 0.08, "df {df}");
        // Verify exact interval log_score and mid-PIT.
        let y_p = 2.0;
        let out = m.predict_with(&[], &[Some(y_p)], 1.0);
        let eta = 1.0 / df;
        let (fa, _) = student_t::cdf_sf((y_p - 0.5 * h - loc) / scale, eta);
        let (fb, _) = student_t::cdf_sf((y_p + 0.5 * h - loc) / scale, eta);
        assert!((out.pred[7] - 0.5 * (fa + fb)).abs() < 1e-12);
        assert!((out.pred[8] - libm::log(fb - fa)).abs() < 1e-11);
    }
    // SkewT, GED, JohnsonSu, Nig under resolution = 0.5.
    let h = 0.5;
    type DrawFn = fn(f64) -> f64;
    let cases: [(DistFamily, DrawFn); 4] = [
        (DistFamily::SkewT, |u| {
            1.0 + 2.0 * skew_t::Shape::new(0.2, 0.3).ppf(u)
        }),
        (DistFamily::Ged, |u| 1.0 + 2.0 * ged::ppf(u, 1.1)),
        (DistFamily::JohnsonSu, |u| {
            johnson_su::ppf(u, &[1.0, libm::log(2.0), 0.5, libm::log(1.5)])
        }),
        (DistFamily::Nig, |u| {
            let a: f64 = 1.5;
            let b: f64 = 0.5;
            let zeta = (a * a - b * b).sqrt();
            nig::ppf(u, &[1.0, libm::log(2.0), b, libm::log(zeta)])
        }),
    ];
    for (family, draw) in cases {
        let mut m = DistFit::new(pos_cfg(
            family,
            Decay::Halflife(f64::INFINITY),
            None,
            Some(h),
        ))
        .unwrap();
        let n = if family == DistFamily::Nig {
            800
        } else {
            2_000
        };
        for u in uniforms(n, 79) {
            let y = round_to_lattice(draw(u), None, h);
            m.step(&[], &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(
            m.withheld(0),
            None,
            "{family:?} withheld {:?}",
            m.withheld(0)
        );
        let out = m.predict_with(&[], &[Some(1.0)], 1.0);
        assert!(
            out.pred.iter().all(|v| v.is_finite()),
            "{family:?}: {:?}",
            out.pred
        );
    }
}

#[test]
fn positive_and_lattice_chunks_save_restore_and_weight_scaling_are_bit_identical() {
    let scale_w = libm::ldexp(1.0, -664);
    for (family, res) in [
        (DistFamily::Lognormal, None),
        (DistFamily::Gamma, None),
        (DistFamily::Weibull, None),
        (DistFamily::Normal, Some(0.5)),
        (DistFamily::Lognormal, Some(0.5)),
        (DistFamily::Gamma, Some(0.5)),
        (DistFamily::Weibull, Some(0.5)),
        (DistFamily::StudentT, Some(0.5)),
    ] {
        let c = pos_cfg(family, Decay::Halflife(300.0), None, res);
        let mut whole = DistFit::new(c.clone()).unwrap();
        let mut split = DistFit::new(c.clone()).unwrap();
        let mut scaled = DistFit::new(c).unwrap();
        let us = uniforms(600, 83);
        let mut reported = 0usize;
        for (i, &u) in us.iter().enumerate() {
            let raw = if family.is_positive() {
                lognormal::ppf_offset(u, 0.5, 0.7)
            } else {
                1.0 + 2.0 * student_t::ppf(u, 0.2)
            };
            let y = match res {
                Some(h) => round_to_lattice(raw, family.is_positive().then_some(0.0), h),
                None => raw,
            };
            let d = 0.5 + (i % 3) as f64 * 0.5;
            let w = 0.5 + (i % 4) as f64 * 0.25;
            if i == 300 {
                let bytes = rmp_serde::to_vec_named(&split.state()).unwrap();
                let st: State = rmp_serde::from_slice(&bytes).unwrap();
                split = DistFit::restore(&st).unwrap();
            }
            let a = whole.step(&[], &[Some(y)], d, w);
            let b = split.step(&[], &[Some(y)], d, w);
            let sc = scaled.step(&[], &[Some(y)], d, w * scale_w);
            assert_eq!(bits(&a), bits(&b), "{family:?} res={res:?} row {i}");
            assert_eq!(bits(&a), bits(&sc), "{family:?} res={res:?} scale row {i}");
            assert_eq!(
                sc.n_eff,
                a.n_eff * scale_w,
                "{family:?} res={res:?} row {i}"
            );
            reported += usize::from(a.pred[0].is_finite());
        }
        assert!(reported > 100, "{family:?} res={res:?}: {reported}");
    }
}

#[test]
fn damaged_positive_and_lattice_states_are_refused_on_restore() {
    // 1. Continuous Gamma missing `gamma_log`
    let mut g = DistFit::new(pos_cfg(
        DistFamily::Gamma,
        Decay::Halflife(50.0),
        None,
        None,
    ))
    .unwrap();
    g.step(&[], &[Some(1.0)], 1.0, 1.0);
    g.step(&[], &[Some(2.0)], 1.0, 1.0);
    let mut bad_g = g.clone();
    bad_g.gamma_log.clear();
    assert!(DistFit::restore(&bad_g.state()).is_err());

    // 2. Continuous Normal with stray `gamma_log` or `fit2`
    let mut n = DistFit::new(pos_cfg(
        DistFamily::Normal,
        Decay::Halflife(50.0),
        None,
        None,
    ))
    .unwrap();
    n.step(&[], &[Some(1.0)], 1.0, 1.0);
    let mut bad_n = n.clone();
    bad_n.fit2.push(fit2::Fit2::new());
    assert!(DistFit::restore(&bad_n.state()).is_err());

    // 3. Weibull missing `fit2`
    let mut w = DistFit::new(pos_cfg(
        DistFamily::Weibull,
        Decay::Halflife(50.0),
        None,
        None,
    ))
    .unwrap();
    w.step(&[], &[Some(1.0)], 1.0, 1.0);
    let mut bad_w = w.clone();
    bad_w.fit2.clear();
    assert!(DistFit::restore(&bad_w.state()).is_err());

    // 4. Negative resolution in saved state
    let mut r = DistFit::new(pos_cfg(
        DistFamily::Normal,
        Decay::Halflife(50.0),
        None,
        Some(0.5),
    ))
    .unwrap();
    r.step(&[], &[Some(1.0)], 1.0, 1.0);
    let mut bad_r = r.clone();
    bad_r.cfg.resolution = Some(-0.5);
    assert!(DistFit::restore(&bad_r.state()).is_err());
}
