use super::*;

fn cfg() -> DistFitCfg {
    DistFitCfg {
        n_targets: 2,
        family: DistFamily::Normal,
        decay: Decay::Halflife(40.0),
        min_weight: 0.0,
        quantiles: vec![0.01, 0.5, 0.95],
        es_levels: vec![0.05],
        floc: None,
        max_state_bytes: None,
        resolution: None,
    }
}

/// A seeded stream: normal draws (Box-Muller on an LCG), irregular clock
/// deltas, unequal weights, the second target absent on every fifth row.
fn stream(n: usize, seed: u64) -> Vec<(Vec<Option<f64>>, f64, f64)> {
    let mut s = seed;
    let mut u = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|i| {
            let z = (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
            let z2 = (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
            let y = vec![Some(3.0 + 2.0 * z), (i % 5 != 4).then_some(-1.0 + 0.5 * z2)];
            let d = 0.5 + u();
            let w = 0.25 + u();
            (y, d, w)
        })
        .collect()
}

fn bits(s: &Step) -> Vec<u64> {
    s.pred.iter().map(|v| v.to_bits()).collect()
}

/// The fit against the definition written out longhand: each learned row's
/// weight times the product of the decay factors since it, and the weighted
/// mean and variance of the rows the target was present on.
#[test]
fn the_fit_is_the_weighted_mean_and_variance_longhand() {
    let c = cfg();
    let rows = stream(400, 7);
    let mut m = DistFit::new(c.clone()).unwrap();
    for (t, (y, d, w)) in rows.iter().enumerate() {
        let step = m.step(&[], y, *d, *w);
        for j in 0..2 {
            // The rows before t, at their decayed weights.
            let mut num = 0.0;
            let mut den = 0.0;
            let mut sq = 0.0;
            let mut lam_since = 1.0;
            for i in (0..t).rev() {
                if let Some(v) = rows[i].0[j] {
                    let om = rows[i].2 * lam_since;
                    den += om;
                    num += om * v;
                    sq += om * v * v;
                }
                lam_since *= c.decay.factor(rows[i].1);
            }
            if den == 0.0 {
                assert!(step.pred[j * 8].is_nan());
                continue;
            }
            let loc = num / den;
            let var = sq / den - loc * loc;
            let (got_loc, got_scale) = (step.pred[j * 8], step.pred[j * 8 + 1]);
            if t >= 2 {
                assert!((got_loc - loc).abs() < 1e-11 * (1.0 + loc.abs()), "row {t}");
                assert!((got_scale * got_scale - var).abs() < 1e-9 * var, "row {t}");
            }
        }
    }
}

/// Every output of a row is a function of the fit before it: the step's
/// report equals what a model that has seen only the earlier rows predicts.
#[test]
fn every_output_is_out_of_sample() {
    let rows = stream(200, 11);
    let mut m = DistFit::new(cfg()).unwrap();
    for (y, d, w) in &rows {
        let before = m.predict_with(&[], y, *d);
        let step = m.step(&[], y, *d, *w);
        assert_eq!(bits(&before), bits(&step));
        assert_eq!(before.n_eff.to_bits(), step.n_eff.to_bits());
    }
}

/// Feeding the stream in pieces, saved and restored between them through
/// msgpack, gives the same rows to the bit as one piece.
#[test]
fn chunks_and_a_save_between_them_change_nothing() {
    let rows = stream(300, 3);
    let mut whole = DistFit::new(cfg()).unwrap();
    let want: Vec<Step> = rows
        .iter()
        .map(|(y, d, w)| whole.step(&[], y, *d, *w))
        .collect();
    for cut in [1, 17, 150, 299] {
        let mut m = DistFit::new(cfg()).unwrap();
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

/// A row of weight 0 learns nothing whatever its value: the fit does not
/// move, only the weights age by the row's decay.
#[test]
fn a_zero_weight_row_learns_nothing() {
    let rows = stream(50, 5);
    for first in [true, false] {
        let mut m = DistFit::new(cfg()).unwrap();
        if !first {
            for (y, d, w) in &rows {
                m.step(&[], y, *d, *w);
            }
        }
        let before: Vec<_> = (0..2).map(|j| m.params(j)).collect();
        let w0 = m.n_eff();
        let s = m.step(&[], &[Some(1e9), Some(-1e9)], 2.0, 0.0);
        assert_eq!(s.n_eff.to_bits(), w0.to_bits());
        for (j, &b) in before.iter().enumerate() {
            let a = m.params(j);
            assert!(a.0.to_bits() == b.0.to_bits() || (a.0.is_nan() && b.0.is_nan()));
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
        assert_eq!(m.n_eff(), w0 * cfg().decay.factor(2.0));
        assert!(m.fit.iter().all(|f| !f.var(0).is_nan()));
    }
}

/// A constant target is a variance of exactly 0: withheld with its reason,
/// every slot not a number, and the state free of NaN; a fixed location
/// at the constant is degenerate the same way.
#[test]
fn a_constant_target_is_withheld_not_divided_by() {
    for floc in [None, Some(0.1)] {
        let mut m = DistFit::new(DistFitCfg {
            n_targets: 1,
            floc,
            ..cfg()
        })
        .unwrap();
        assert_eq!(m.withheld(0), Some(DistWithheld::NoWeight));
        for _ in 0..100 {
            let s = m.step(&[], &[Some(0.1)], 1.0, 1.0);
            assert!(s.pred.iter().all(|v| v.is_nan()));
            assert_eq!(m.withheld(0), Some(DistWithheld::DegenerateVariance));
        }
        assert!(m.params(0).1 == 0.0);
        // One different value ends it.
        m.step(&[], &[Some(0.3)], 1.0, 1.0);
        assert_eq!(m.withheld(0), None);
        assert!(
            m.step(&[], &[Some(0.1)], 1.0, 1.0)
                .pred
                .iter()
                .all(|v| v.is_finite())
        );
    }
}

/// Each target's `min_weight` is read against its own weight.
#[test]
fn min_weight_reads_each_targets_own_weight() {
    let mut m = DistFit::new(DistFitCfg {
        decay: Decay::Lam(1.0),
        min_weight: 3.5,
        ..cfg()
    })
    .unwrap();
    for i in 0..4 {
        m.step(
            &[],
            &[Some(i as f64), (i % 2 == 0).then_some(i as f64)],
            1.0,
            1.0,
        );
    }
    assert_eq!(m.withheld(0), None);
    assert_eq!(m.withheld(1), Some(DistWithheld::MinWeight));
    let mut w = Vec::new();
    assert!(m.target_n_eff_into(&mut w));
    assert_eq!(w, vec![4.0, 2.0]);
}

/// The normal's quantiles and shortfalls in closed form, and on a long
/// realistic stream the fit near the truth, the PIT near uniform and the
/// quantiles covering their levels.
#[test]
fn a_long_stream_is_calibrated() {
    let mut m = DistFit::new(DistFitCfg {
        decay: Decay::Halflife(2000.0),
        ..cfg()
    })
    .unwrap();
    let rows = stream(40_000, 13);
    let (mut pit_sum, mut n, mut below) = (0.0, 0.0, [0.0; 3]);
    for (t, (y, d, w)) in rows.iter().enumerate() {
        let s = m.step(&[], y, *d, *w);
        if t > 1000 {
            let v = y[0].unwrap();
            pit_sum += s.pred[6];
            n += 1.0;
            for (k, b) in below.iter_mut().enumerate() {
                *b += f64::from(u8::from(v <= s.pred[2 + k]));
            }
            // The median is the location; the shortfall lies below the
            // quantile at its level.
            assert_eq!(s.pred[3], s.pred[0]);
            let q05 = s.pred[0] + s.pred[1] * crate::special::ndtri(0.05);
            assert!(s.pred[5] < q05);
            // φ(Φ⁻¹(0.05)) / 0.05, as scipy's `norm.pdf(norm.ppf(0.05)) / 0.05` gives it.
            let es = s.pred[0] - 2.062_712_807_507_425_3 * s.pred[1];
            assert!((s.pred[5] - es).abs() < 1e-13 * (1.0 + es.abs()));
        }
    }
    let (loc, scale) = m.params(0);
    assert!((loc - 3.0).abs() < 0.15, "{loc}");
    assert!((scale - 2.0).abs() < 0.1, "{scale}");
    assert!((pit_sum / n - 0.5).abs() < 0.01, "{}", pit_sum / n);
    for (b, p) in below.iter().zip([0.01, 0.5, 0.95]) {
        assert!((b / n - p).abs() < 0.015, "{} against {p}", b / n);
    }
}

/// With a fixed location, the scale is the root of the weighted mean square
/// about it, and the location reported is the fixed one.
#[test]
fn a_fixed_location_fits_the_scale_about_it() {
    let mut m = DistFit::new(DistFitCfg {
        n_targets: 1,
        decay: Decay::Lam(1.0),
        floc: Some(1.0),
        ..cfg()
    })
    .unwrap();
    for (v, w) in [(2.0, 1.0), (0.0, 3.0), (4.0, 2.0)] {
        m.step(&[], &[Some(v)], 1.0, w);
    }
    let (loc, scale) = m.params(0);
    assert_eq!(loc, 1.0);
    let want = ((1.0 + 3.0 + 2.0 * 9.0) / 6.0_f64).sqrt();
    assert!((scale - want).abs() < 1e-15);
}

#[test]
fn bad_settings_are_refused() {
    for c in [
        DistFitCfg {
            n_targets: 0,
            ..cfg()
        },
        DistFitCfg {
            quantiles: vec![0.0],
            ..cfg()
        },
        DistFitCfg {
            es_levels: vec![1.0],
            ..cfg()
        },
        DistFitCfg {
            floc: Some(f64::NAN),
            ..cfg()
        },
        DistFitCfg {
            min_weight: -1.0,
            ..cfg()
        },
        DistFitCfg {
            decay: Decay::Halflife(0.0),
            ..cfg()
        },
    ] {
        assert!(DistFit::new(c).is_err());
    }
}

/// The GED family, one target, no decay: a shuffled quantile grid of a heavy
/// GED is recovered, its shape reported in the shape slot, and identified.
#[test]
fn the_ged_family_recovers_its_fit_and_reports_its_shape() {
    let cfg = DistFitCfg {
        n_targets: 1,
        family: DistFamily::Ged,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        quantiles: vec![0.05, 0.5, 0.95],
        es_levels: vec![0.05],
        floc: None,
        max_state_bytes: None,
        resolution: None,
    };
    let mut m = DistFit::new(cfg).unwrap();
    let n = 4_000usize;
    let mut last = None;
    for i in 0..n {
        let k = (i * 7919) % n;
        let y = 1.0 + 2.0 * ged::ppf((k as f64 + 0.5) / n as f64, 1.2);
        last = Some(m.step(&[], &[Some(y)], 1.0, 1.0));
    }
    let (loc, scale) = m.params(0);
    let nu = m.nu(0).expect("the GED fit has started");
    assert!((loc - 1.0).abs() < 0.05, "loc {loc}");
    assert!((scale - 2.0).abs() < 0.1, "scale {scale}");
    assert!((nu - 1.2).abs() < 0.1, "ν {nu}");
    assert_eq!(m.withheld(0), None);
    // The shape slot follows the scale, as the t's df does.
    let step = last.unwrap();
    let per = m.cfg().slots();
    assert_eq!(per, 4 + 1 + 3 + 1);
    assert!(step.pred[2].is_finite() && step.pred[2] > 0.0);
}

/// The GED's shortfall at a level above the median, where its tail's point
/// is in the upper half: a number on every reporting row (it was not a
/// number, with no reason), and the slots of every level on both sides of
/// ½ the mean below the level's quantile.
#[test]
fn the_ged_shortfall_reports_above_the_median() {
    let levels = vec![0.05, 0.5, 0.6, 0.95];
    let cfg = DistFitCfg {
        n_targets: 1,
        family: DistFamily::Ged,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        quantiles: vec![],
        es_levels: levels.clone(),
        floc: None,
        max_state_bytes: None,
        resolution: None,
    };
    let mut m = DistFit::new(cfg).unwrap();
    let mut reasons = Vec::new();
    let mut out = Step::default();
    let mut reported = 0;
    for (i, u) in uniforms(5_000, 21).into_iter().enumerate() {
        let y = 1.0 + 2.0 * ged::ppf(u, 1.0);
        m.step_reasons_into(&[], &[Some(y)], 1.0, 1.0, &mut out, &mut reasons);
        if reasons[0].is_none() {
            reported += 1;
            for (k, level) in levels.iter().enumerate() {
                assert!(out.pred[3 + k].is_finite(), "row {i} level {level}");
            }
        }
    }
    assert!(reported > 1_000, "{reported} rows reported");
    let (loc, scale) = m.params(0);
    let nu = m.nu(0).unwrap();
    let step = m.predict_with(&[], &[None], 1.0);
    for (k, &a) in levels.iter().enumerate() {
        assert_eq!(step.pred[3 + k], loc + scale * ged::lower_es(a, nu));
    }
    // a shortfall rises with its level
    assert!(step.pred[3..7].windows(2).all(|w| w[0] < w[1]));
}

/// A seeded uniform on (0, 1), for the families' draws by their quantile.
fn uniforms(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        })
        .collect()
}

fn jsu_cfg(decay: Decay) -> DistFitCfg {
    DistFitCfg {
        n_targets: 1,
        family: DistFamily::JohnsonSu,
        decay,
        min_weight: 0.0,
        quantiles: vec![0.05, 0.5, 0.95],
        es_levels: vec![0.05],
        floc: None,
        max_state_bytes: None,
        resolution: None,
    }
}

/// Johnson's SU, one target, no decay: a random sample is recovered, its
/// shape reported in the two shape slots, and every slot is the closed form
/// at the fit.
#[test]
fn the_johnson_su_family_recovers_its_fit_and_reports_its_shape() {
    let truth = [1.0, libm::log(2.0), 0.5, libm::log(1.5)];
    let mut m = DistFit::new(jsu_cfg(Decay::Halflife(f64::INFINITY))).unwrap();
    for u in uniforms(6_000, 11) {
        m.step(&[], &[Some(johnson_su::ppf(u, &truth))], 1.0, 1.0);
    }
    let (loc, scale) = m.params(0);
    let (gam, del) = m.johnson_su_shape(0).expect("started");
    assert!((loc - 1.0).abs() < 0.15, "ξ {loc}");
    assert!((scale / 2.0 - 1.0).abs() < 0.1, "λ {scale}");
    assert!((gam - 0.5).abs() < 0.15, "γ {gam}");
    assert!((del / 1.5 - 1.0).abs() < 0.1, "δ {del}");
    assert_eq!(m.withheld(0), None);
    let step = m.predict_with(&[], &[Some(0.3)], 1.0);
    let th = m.jsu_natural(0).unwrap();
    assert_eq!((th[0], libm::exp(th[1])), (loc, scale));
    assert_eq!(m.cfg().slots(), 4 + 2 + 3 + 1);
    assert_eq!(step.pred[2], gam);
    assert_eq!(step.pred[3], del);
    assert_eq!(step.pred[4], johnson_su::ppf(0.05, &th));
    assert_eq!(step.pred[7], johnson_su::lower_es(0.05, &th));
    assert_eq!(step.pred[8], johnson_su::cdf(0.3, &th));
    assert_eq!(step.pred[9], johnson_su::log_density(0.3, &th));
}

/// Over a regime change under decay (from row 3,000 the location 3 further
/// on and the scale four times), every fit a four-parameter family reports
/// after the change is within three times the noise bound of the maximum of
/// the whole decayed likelihood, by the exact decrement of every learned
/// row; the fit reports before the change; and the rows it withholds are
/// `not_converged` or `shape_unidentified`. Returns the rows withheld as
/// not converged after the change.
fn regime_change_is_never_reported_far_from_the_maximum(
    cfg: DistFitCfg,
    draw: impl Fn(f64, bool) -> f64,
    exact: impl Fn(&DistFit, &[(f64, f64)]) -> Option<(f64, f64)>,
) -> usize {
    let hl = 500.0;
    let lam = Decay::Halflife(hl).factor(1.0);
    let mut m = DistFit::new(DistFitCfg {
        decay: Decay::Halflife(hl),
        ..cfg
    })
    .unwrap();
    let us = uniforms(3_200, 5);
    let mut ys = Vec::new();
    let mut withheld = 0;
    for (i, u) in us.iter().enumerate() {
        let reason = m.withheld(0);
        if i == 2_999 {
            assert_eq!(reason, None, "reported before the change");
        }
        if i >= 3_000 && i % 10 == 0 && reason.is_none() {
            let k = ys.len();
            let rows: Vec<(f64, f64)> = ys
                .iter()
                .enumerate()
                .map(|(j, &y)| (y, lam.powi((k - 1 - j) as i32)))
                .collect();
            let (dec, bound) = exact(&m, &rows).unwrap();
            assert!(dec < 3.0 * bound, "row {i}: {dec} vs {bound}");
        }
        withheld += usize::from(i >= 3_000 && reason == Some(DistWithheld::NotConverged));
        let y = draw(*u, i >= 3_000);
        ys.push(y);
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    withheld
}

#[test]
fn a_regime_change_under_decay_is_never_reported_far_from_the_johnson_su_maximum() {
    let before = [1.0, libm::log(2.0), 0.5, libm::log(1.5)];
    let after = [4.0, libm::log(8.0), 0.5, libm::log(1.5)];
    regime_change_is_never_reported_far_from_the_maximum(
        jsu_cfg(Decay::Halflife(500.0)),
        |u, late| johnson_su::ppf(u, if late { &after } else { &before }),
        |m, rows| m.jsu[0].exact_decrement::<JsuFree>(rows, false),
    );
}

/// A row of weight 0 on no clock delta changes nothing in a started fit.
#[test]
fn a_zero_weight_row_leaves_the_johnson_su_fit_as_it_was() {
    let truth = [1.0, libm::log(2.0), 0.5, libm::log(1.5)];
    let mut m = DistFit::new(jsu_cfg(Decay::Halflife(200.0))).unwrap();
    for u in uniforms(500, 3) {
        m.step(&[], &[Some(johnson_su::ppf(u, &truth))], 1.0, 1.0);
    }
    let before = m.clone();
    m.step(&[], &[Some(9.0)], 0.0, 0.0);
    assert_eq!(m, before);
}

/// Decay ages the fit's weight: after a gap the target's weight is the
/// decayed one and the trusted share decays with it, so the status is
/// unchanged by the gap alone.
#[test]
fn a_gap_decays_the_johnson_su_weights_together() {
    let truth = [1.0, libm::log(2.0), 0.5, libm::log(1.5)];
    let mut m = DistFit::new(jsu_cfg(Decay::Halflife(200.0))).unwrap();
    for u in uniforms(2_000, 9) {
        m.step(&[], &[Some(johnson_su::ppf(u, &truth))], 1.0, 1.0);
    }
    let reason = m.withheld(0);
    let w = m.fit[0].n_eff();
    m.step(&[], &[None], 200.0, 1.0);
    assert!((m.fit[0].n_eff() / w - 0.5).abs() < 1e-12);
    assert_eq!(m.withheld(0), reason);
}

fn nig_cfg(decay: Decay, floc: Option<f64>) -> DistFitCfg {
    DistFitCfg {
        family: DistFamily::Nig,
        floc,
        ..jsu_cfg(decay)
    }
}

/// scipy's `(a, b, loc, scale)` as `nig`'s `θ`.
fn nig_theta(a: f64, b: f64, loc: f64, scale: f64) -> [f64; 4] {
    [loc, libm::log(scale), b, 0.5 * libm::log(a * a - b * b)]
}

/// The normal inverse Gaussian's distribution function and quantile at one
/// point each, scipy's `norminvgauss(a = 1.5, b = 0.5, loc = 1, scale = 2)`
/// by mpmath at 30 digits (the density integrated in `asinh`). A test that
/// draws thousands of quantiles reads it first, so a wrong integral fails here
/// at once rather than after the draws.
pub(super) fn assert_nig_quadrature() {
    let th = nig_theta(1.5, 0.5, 1.0, 2.0);
    assert!((nig::cdf(0.3, &th) - 0.184_201_774_183_601_7).abs() < 1e-9);
    assert!((nig::ppf(0.2, &th) - 0.380_660_216_687_253_7).abs() < 1e-9);
}

/// The normal inverse Gaussian, one target, no decay: a random sample is
/// recovered, scipy's `a` and `b` reported in the shape slots, and every slot
/// is the family's own function at the fit.
#[test]
fn the_nig_family_recovers_its_fit_and_reports_its_shape() {
    assert_nig_quadrature();
    let truth = nig_theta(1.5, 0.5, 1.0, 2.0);
    let mut m = DistFit::new(nig_cfg(Decay::Halflife(f64::INFINITY), None)).unwrap();
    for u in uniforms(6_000, 11) {
        m.step(&[], &[Some(nig::ppf(u, &truth))], 1.0, 1.0);
    }
    let (loc, scale) = m.params(0);
    let (a, b) = m.nig_shape(0).expect("started");
    assert!((loc - 1.0).abs() < 0.2, "loc {loc}");
    assert!((scale / 2.0 - 1.0).abs() < 0.15, "scale {scale}");
    assert!((a / 1.5 - 1.0).abs() < 0.2, "a {a}");
    assert!((b - 0.5).abs() < 0.2, "b {b}");
    assert_eq!(m.withheld(0), None);
    let step = m.predict_with(&[], &[Some(0.3)], 1.0);
    let th = nig_theta(a, b, loc, scale);
    assert_eq!(step.pred[2], a);
    assert_eq!(step.pred[3], b);
    let close = |x: f64, y: f64| (x - y).abs() <= 1e-12 * x.abs().max(1.0);
    assert!(close(step.pred[4], nig::ppf(0.05, &th)));
    assert!(close(step.pred[7], nig::lower_es(0.05, &th)));
    assert!(close(step.pred[8], nig::cdf(0.3, &th)));
    assert!(close(step.pred[9], nig::log_density(0.3, &th)));
}

/// A quantile level whose solve does not meet its tolerance within its
/// steps is withheld by name: that level's quantile and shortfall are not a
/// number, the target's reason is `level_not_converged`, and every other
/// value reports (here the solve is held to one step, which no level meets).
#[test]
fn an_unconverged_nig_level_is_withheld_by_name() {
    assert_nig_quadrature();
    let truth = nig_theta(1.5, 0.5, 1.0, 2.0);
    let mut m = DistFit::new(nig_cfg(Decay::Halflife(f64::INFINITY), None)).unwrap();
    for u in uniforms(6_000, 11) {
        m.step(&[], &[Some(nig::ppf(u, &truth))], 1.0, 1.0);
    }
    let mut reasons = Vec::new();
    let full = m.predict_reasons(&[Some(0.3)], &mut reasons);
    assert_eq!(reasons, vec![None]);
    nig::STEPS_CAP.with(|c| c.set(1));
    let mut reasons = Vec::new();
    let cut = m.predict_reasons(&[Some(0.3)], &mut reasons);
    nig::STEPS_CAP.with(|c| c.set(200));
    assert_eq!(reasons, vec![Some(DistWithheld::LevelNotConverged)]);
    assert_eq!(
        DistWithheld::LevelNotConverged.name(),
        "level_not_converged"
    );
    for (k, (c, f)) in cut.pred.iter().zip(&full.pred).enumerate() {
        if (4..8).contains(&k) {
            assert!(c.is_nan(), "slot {k}: {c}");
        } else {
            assert_eq!(c.to_bits(), f.to_bits(), "slot {k}");
        }
    }
}

/// Under a fixed location the fit steps scipy's `loc` held at `floc`: the
/// reported `loc` is `floc` and the rest is recovered.
#[test]
fn the_nig_family_at_a_fixed_location_holds_it() {
    assert_nig_quadrature();
    let truth = nig_theta(1.5, 0.5, 1.0, 2.0);
    let mut m = DistFit::new(nig_cfg(Decay::Halflife(f64::INFINITY), Some(1.0))).unwrap();
    for u in uniforms(6_000, 13) {
        m.step(&[], &[Some(nig::ppf(u, &truth))], 1.0, 1.0);
    }
    let (loc, scale) = m.params(0);
    let (a, b) = m.nig_shape(0).expect("started");
    assert_eq!(loc, 1.0);
    assert!((scale / 2.0 - 1.0).abs() < 0.15, "scale {scale}");
    assert!((a / 1.5 - 1.0).abs() < 0.2, "a {a}");
    assert!((b - 0.5).abs() < 0.2, "b {b}");
}

#[test]
fn a_regime_change_under_decay_is_never_reported_far_from_the_nig_maximum() {
    assert_nig_quadrature();
    let before = nig_theta(1.5, 0.5, 1.0, 2.0);
    let after = nig_theta(1.5, 0.5, 4.0, 8.0);
    regime_change_is_never_reported_far_from_the_maximum(
        nig_cfg(Decay::Halflife(500.0), None),
        |u, late| nig::ppf(u, if late { &after } else { &before }),
        |m, rows| m.nig[0].exact_decrement::<NigFree>(rows, false),
    );
}

#[test]
fn a_zero_weight_row_leaves_the_nig_fit_as_it_was() {
    assert_nig_quadrature();
    let truth = nig_theta(1.5, 0.5, 1.0, 2.0);
    let mut m = DistFit::new(nig_cfg(Decay::Halflife(200.0), None)).unwrap();
    for u in uniforms(500, 3) {
        m.step(&[], &[Some(nig::ppf(u, &truth))], 1.0, 1.0);
    }
    let before = m.clone();
    m.step(&[], &[Some(9.0)], 0.0, 0.0);
    assert_eq!(m, before);
}

mod infinite;
mod positive;

/// Scaling every weight changes nothing but the weights, down to weights
/// whose squares are 0 in a double: every family's report under weights
/// scaled by `2⁻⁶⁶⁴` (about `10⁻²⁰⁰`, a power of two, so each product is
/// exact) is the unscaled report to the bit, its `n_eff` scaled with them.
#[test]
fn scaling_every_weight_to_ten_to_the_minus_two_hundred_changes_nothing_else() {
    let scale = libm::ldexp(1.0, -664);
    for family in DistFamily::ALL {
        let c = DistFitCfg {
            family,
            decay: Decay::Halflife(300.0),
            ..cfg()
        };
        let (mut a, mut b) = (DistFit::new(c.clone()).unwrap(), DistFit::new(c).unwrap());
        let mut reported = 0;
        for (y, d, w) in stream(1_500, 31) {
            let (sa, sb) = (a.step(&[], &y, d, w), b.step(&[], &y, d, w * scale));
            assert_eq!(bits(&sa), bits(&sb), "{family:?}");
            assert_eq!(sb.n_eff, sa.n_eff * scale, "{family:?}");
            reported += usize::from(sa.pred[0].is_finite());
        }
        assert!(reported > 100, "{family:?}: {reported}");
    }
}

/// One far value early in a t(4) stream under the normal inverse Gaussian,
/// whose tails are exponential, so a row's score grows with its distance and
/// one row can own the shape (review 584 B3b). The verdict is read against
/// that row's pull on the maximum: its influence `gᵀ (W I)⁻¹ g` at the fit,
/// in units of the maximum's own 95% noise `χ²₄(0.95)`. A value of 1,000 at
/// row 5 holds the shape (scipy's maximum of the first 20,000 rows reads `a`
/// 0.49 where the rows without it read 0.89, and the fit is within its bound
/// of that maximum by the exact decrement): its influence is 15 to 17 times
/// the noise through row 20,000, and every such row is withheld; it falls to
/// 2 by row 500,000, where the fit converges for good. A value of 100 pulls
/// a hundredth as hard: under half the noise from row 16,000, and no row
/// there is withheld.
#[test]
#[ignore = "extended: 80,000 rows of the normal inverse Gaussian's quadrature"]
fn one_far_value_holds_the_nig_until_its_pull_is_within_the_noise() {
    use super::fit4::Family4;
    for (far, held) in [(1_000.0, true), (100.0, false)] {
        for seed in [1u64, 2] {
            let mut m = DistFit::new(nig_cfg(Decay::Halflife(f64::INFINITY), None)).unwrap();
            for (i, u) in uniforms(20_000, seed).into_iter().enumerate() {
                let y = if i == 5 { far } else { student_t::ppf(u, 0.25) };
                m.step(&[], &[Some(y)], 1.0, 1.0);
                if i < 16_000 || i % 500 != 0 {
                    continue;
                }
                let th = m.nig[0].theta().expect("started");
                let (_, g) = NigFree::eval(far, &th).unwrap();
                let info = super::trusted::full::<4, 10>(&NigFree::info(&th).unwrap())
                    .map(|r| r.map(|v| v * (i + 1) as f64));
                let x = super::trusted::solve(&info, &g, [true; 4]).unwrap();
                let pull = super::trusted::dot(&g, &x) / super::trusted::CHI2_95[3];
                let withheld = m.withheld(0) == Some(DistWithheld::NotConverged);
                if held {
                    assert!(
                        pull > 4.0 && withheld,
                        "{far} seed {seed} row {i}: pull {pull}"
                    );
                } else {
                    assert!(
                        pull < 1.0 && !withheld,
                        "{far} seed {seed} row {i}: pull {pull}"
                    );
                }
            }
        }
    }
}

/// `dist_fit` calls no platform math library: its decay is
/// `Decay::portable_factor`, every `ln`, `exp` and `pow` of its families
/// and of the special functions they read is the `libm` crate's, and a
/// power is a product, since `powi` is the C library's `pow` on Windows.
/// A fit by likelihood starts where its optimizer's comparisons at the
/// rounding stop, so a platform's last bit chose the GED's fit on one
/// Windows image (shape 9·10⁻⁹ apart at row 600 of its golden). This finds
/// a call that would bring one back on the platform the change is made on.
#[test]
fn no_platform_math_library_is_called() {
    let files = [
        ("dist_fit.rs", include_str!("../dist_fit.rs")),
        ("fit2.rs", include_str!("fit2.rs")),
        ("fit4.rs", include_str!("fit4.rs")),
        ("gamma.rs", include_str!("gamma.rs")),
        ("ged.rs", include_str!("ged.rs")),
        ("ged/fit.rs", include_str!("ged/fit.rs")),
        ("johnson_su.rs", include_str!("johnson_su.rs")),
        ("lattice.rs", include_str!("lattice.rs")),
        ("lognormal.rs", include_str!("lognormal.rs")),
        ("nig.rs", include_str!("nig.rs")),
        ("skew_t.rs", include_str!("skew_t.rs")),
        ("skewt_fit.rs", include_str!("skewt_fit.rs")),
        ("start.rs", include_str!("start.rs")),
        ("student_t.rs", include_str!("student_t.rs")),
        ("t_fit.rs", include_str!("t_fit.rs")),
        ("trusted.rs", include_str!("trusted.rs")),
        ("weibull.rs", include_str!("weibull.rs")),
        ("special.rs", include_str!("../special.rs")),
        ("special/gamma.rs", include_str!("../special/gamma.rs")),
        ("special/normal.rs", include_str!("../special/normal.rs")),
        ("special/bessel.rs", include_str!("../special/bessel.rs")),
        ("special/beta.rs", include_str!("../special/beta.rs")),
    ];
    let platform = [
        ".ln(",
        ".ln_1p(",
        ".log(",
        ".log2(",
        ".log10(",
        ".exp(",
        ".exp2(",
        ".exp_m1(",
        ".powf(",
        ".powi(",
        ".sin(",
        ".cos(",
        ".tan(",
        ".sinh(",
        ".cosh(",
        ".tanh(",
        ".asin(",
        ".acos(",
        ".atan(",
        ".atan2(",
        ".cbrt(",
        ".hypot(",
        "f64::ln",
        "f64::exp",
        "f64::pow",
        "decay.factor(",
    ];
    for (name, src) in files {
        // the library's code: a file's own tests come after this mark, once
        // the one-line declarations of test modules kept in files of their
        // own are set aside
        let mut kept = String::new();
        let mut lines = src.lines().peekable();
        while let Some(line) = lines.next() {
            let declared = lines
                .peek()
                .is_some_and(|next| next.trim_start().starts_with("mod ") && next.ends_with(';'));
            if line.trim() == "#[cfg(test)]" && declared {
                lines.next();
                continue;
            }
            kept.push_str(line);
            kept.push('\n');
        }
        let code = kept.split("#[cfg(test)]").next().unwrap();
        for call in platform {
            assert!(
                !code.contains(call),
                "{name} calls `{call}`: route it through `libm` or `Decay::portable_factor`"
            );
        }
    }
}

/// PLAN 655 (THY-09 (c)): a level so near 0 that the normal's quantile is
/// not a finite double (`exp(x²/2)` in `ndtri`'s correction overflows) is
/// refused in a new bank, by name, on both sides of the edge; the level at
/// the edge reports a finite quantile and shortfall on every family's fit
/// that reads it; and a state saved with such a level still loads (the
/// refusal is `refuse_unusable`'s, not `validate`'s).
#[test]
fn a_level_whose_normal_quantile_is_not_finite_is_refused_for_a_new_bank() {
    use crate::special::ndtri;
    // The least level with a finite normal quantile, by bisection on the
    // doubles' bits.
    let (mut lo, mut hi) = (0u64, f64::MIN_POSITIVE.to_bits());
    assert!(ndtri(f64::from_bits(hi)).is_finite());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if ndtri(f64::from_bits(mid)).is_finite() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let (edge, below) = (f64::from_bits(hi), f64::from_bits(lo));
    assert!(edge > 1e-312 && edge < 1e-300, "{edge:e}");
    for (q, es) in [(vec![below, 0.5], vec![0.05]), (vec![0.5], vec![below])] {
        let c = DistFitCfg {
            quantiles: q,
            es_levels: es,
            ..cfg()
        };
        assert!(DistFit::new(c.clone()).is_ok(), "a load builds it");
        let err = c.refuse_unusable().unwrap_err();
        assert!(
            err.contains("normal quantile") && err.contains(&format!("{below:e}")),
            "{err}"
        );
    }
    let c = DistFitCfg {
        quantiles: vec![edge, 0.5],
        es_levels: vec![edge],
        ..cfg()
    };
    assert!(c.refuse_unusable().is_ok());
    let mut m = DistFit::new(c.clone()).unwrap();
    let rows = stream(200, 3);
    let mut last = None;
    for (y, d, w) in &rows {
        last = Some(m.step(&[], y, *d, *w));
    }
    let out = last.unwrap();
    // loc, scale, the two quantiles, the shortfall: all finite at the edge.
    assert!(
        out.pred[..5].iter().all(|v| v.is_finite()),
        "{:?}",
        out.pred
    );
    // A state holding a level below the edge (saved by a release that did
    // not refuse it) still loads.
    let mut held = m.clone();
    held.cfg.quantiles[0] = below;
    let s = held.state();
    assert!(DistFit::restore(&s).is_ok());
}
