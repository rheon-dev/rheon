//! The state's byte bound, the refusals and thresholds, the forgetting of an
//! aged weight and the lattice scores, each held at the edge where one
//! operator decides.

use super::*;

fn cfg(family: DistFamily) -> DistFitCfg {
    DistFitCfg {
        n_targets: 1,
        family,
        decay: Decay::Halflife(1.0),
        min_weight: 0.0,
        quantiles: vec![0.05, 0.5],
        es_levels: vec![0.05],
        floc: None,
        max_state_bytes: None,
        resolution: None,
    }
}

/// The numbers a fit of `p` parameters holds: the parameters, the anchor and
/// the trusted score (`p` each), the trusted curvature (`p(p+1)/2`), the
/// trusted weight and, where the family keeps it, the expected information.
fn fit_numbers(p: u64, info: bool) -> u64 {
    3 * p + p * (p + 1) / 2 + 1 + if info { p * (p + 1) / 2 } else { 0 }
}

/// The counts are [`DistFitCfg::target_bytes`]' own account of the fields a
/// target holds, a ceiling on the state in memory rather than the size of a
/// saved one, which packs each number with a tag of its own.
///
/// A target's state outside its start's buffer is its moments (the weight, a
/// mean, its low part and a second moment: 32 bytes) and, for a fit by
/// likelihood, eight bytes per number of its family: the Kish ratio (and, for
/// the four-parameter families, the two shape statistics), the fit, and the
/// last try of its start (a candidate of `p` coordinates; the four-parameter
/// families also keep the wait and the need).
#[test]
fn a_targets_bytes_are_its_moments_and_its_familys_numbers() {
    let two_parameter = 1 + fit_numbers(2, true) + 2;
    let t = 1 + fit_numbers(3, false) + 3;
    let t_lattice = 1 + fit_numbers(3, true) + 3;
    let skewt = 1 + fit_numbers(4, false) + 4;
    // Kish ratio and the skew and kurtosis statistics, the fit with its
    // information (33 numbers, rounded up to 34), and a try of 5.
    let four = 3 + (fit_numbers(4, true) + 1) + 5;
    for (family, resolution, numbers) in [
        (DistFamily::Weibull, None, two_parameter),
        (DistFamily::Weibull, Some(0.1), two_parameter),
        (DistFamily::Normal, Some(0.1), two_parameter),
        (DistFamily::Lognormal, Some(0.1), two_parameter),
        (DistFamily::Gamma, Some(0.1), two_parameter),
        (DistFamily::StudentT, None, t),
        (DistFamily::StudentT, Some(0.1), t_lattice),
        (DistFamily::Ged, None, t),
        (DistFamily::SkewT, None, skewt),
        (DistFamily::JohnsonSu, None, four),
        (DistFamily::Nig, None, four),
    ] {
        let mut c = cfg(family);
        c.resolution = resolution;
        assert_eq!(
            c.target_bytes(),
            32 + 8 * numbers,
            "{family:?} {resolution:?}"
        );
    }
    // The exact one-pass families keep their moments, and gamma a second
    // set for the logarithms.
    assert_eq!(cfg(DistFamily::Normal).target_bytes(), 32);
    assert_eq!(cfg(DistFamily::Lognormal).target_bytes(), 32);
    assert_eq!(cfg(DistFamily::Gamma).target_bytes(), 64);
}

/// A cap that holds no row of a start's buffer beside the fits is refused by
/// that name, and one with room for a single row is not. A spec with no
/// target is refused for its targets, not for the buffer.
#[test]
fn a_cap_that_holds_no_start_row_is_refused_and_one_row_of_room_is_not() {
    let named = "holds no row of a start's buffer";
    for n_targets in [1, 2] {
        let mut c = cfg(DistFamily::SkewT);
        c.n_targets = n_targets;
        let fixed = n_targets as u64 * c.target_bytes() + 16;
        c.max_state_bytes = Some(fixed);
        let e = c.validate().unwrap_err();
        assert!(e.contains(named), "{e}");
        c.max_state_bytes = Some(fixed + n_targets as u64 * start::ROW_BYTES);
        assert_eq!(c.validate(), Ok(()), "{n_targets} targets");
    }
    let mut c = cfg(DistFamily::SkewT);
    c.n_targets = 0;
    c.max_state_bytes = Some(1);
    let e = c.validate().unwrap_err();
    assert!(e.contains("at least one target"), "{e}");
    assert!(!e.contains(named), "{e}");
}

/// The smallest normal double is a weight: it is learned and it is not
/// forgotten. Half of it, a subnormal, is a weight of 0.
#[test]
fn the_smallest_normal_weight_is_learned_and_a_subnormal_one_is_not() {
    let mut c = cfg(DistFamily::Normal);
    c.decay = Decay::Halflife(f64::INFINITY);
    let mut m = DistFit::new(c.clone()).unwrap();
    m.step(&[], &[Some(1.0)], 1.0, f64::MIN_POSITIVE);
    assert_eq!(m.n_eff(), f64::MIN_POSITIVE);
    assert_ne!(m.withheld(0), Some(DistWithheld::NoWeight));
    let mut m = DistFit::new(c).unwrap();
    m.step(&[], &[Some(1.0)], 1.0, f64::MIN_POSITIVE / 2.0);
    assert_eq!(m.n_eff(), 0.0);
    assert_eq!(m.withheld(0), Some(DistWithheld::NoWeight));
}

/// `min_weight` is reached by a weight equal to it, and missed by less.
#[test]
fn a_weight_equal_to_min_weight_reports() {
    let mut c = cfg(DistFamily::Normal);
    c.decay = Decay::Halflife(f64::INFINITY);
    c.min_weight = 3.0;
    let mut m = DistFit::new(c).unwrap();
    m.step(&[], &[Some(1.0)], 1.0, 1.0);
    m.step(&[], &[Some(2.0)], 1.0, 1.0);
    assert_eq!(m.withheld(0), Some(DistWithheld::MinWeight));
    m.step(&[], &[Some(4.0)], 1.0, 1.0);
    assert_eq!(m.withheld(0), None);
}

/// Every family's fit by likelihood, with the data its start reads.
fn likelihood_cfgs() -> Vec<DistFitCfg> {
    let mut lattice = cfg(DistFamily::Normal);
    lattice.resolution = Some(0.01);
    vec![
        lattice,
        cfg(DistFamily::StudentT),
        cfg(DistFamily::SkewT),
        cfg(DistFamily::Ged),
    ]
}

/// `n` draws of a skewed, positive-tailed stream, the same on every run.
fn skewed(n: usize) -> Vec<f64> {
    let mut s = 7u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let z = crate::special::ndtri(((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64);
            1.0 + 0.5 * z + 0.3 * z * z.abs()
        })
        .collect()
}

/// The target's part of a model's state, serialized: its moments and its
/// family's fit, without the model's own weight.
fn target_state(m: &DistFit) -> serde_json::Value {
    let v = serde_json::to_value(m).unwrap();
    ["fit", "t", "skewt", "ged", "fit2"]
        .iter()
        .map(|k| (k.to_string(), v[*k].clone()))
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// A weight aged below the smallest normal double is forgotten: the next row
/// finds the target as fresh as a stream starting on it. Aged to exactly that
/// double it is still held. 4,096 unit rows with no time between them put the
/// weight at exactly `2¹²`, so a gap of `1,034` half-lives leaves exactly
/// `2⁻¹⁰²²` and a gap of `1,040` leaves `2⁻¹⁰²⁸`.
#[test]
fn a_weight_aged_below_the_smallest_normal_double_is_forgotten() {
    let history = skewed(4_096);
    for c in likelihood_cfgs() {
        let mut m = DistFit::new(c.clone()).unwrap();
        for v in &history {
            m.step(&[], &[Some(*v)], 0.0, 1.0);
        }
        assert_eq!(m.n_eff(), 4096.0);
        let started = |m: &DistFit| m.start_rows_held() == 0;
        assert!(started(&m), "{:?}: the history takes the start", c.family);

        let mut fresh = DistFit::new(c.clone()).unwrap();
        fresh.step(&[], &[Some(0.7)], 1.0, 1.0);

        let mut kept = m.clone();
        kept.step(&[], &[Some(0.7)], 1_034.0, 1.0);
        assert!(started(&kept), "{:?}: kept at the edge", c.family);
        assert_ne!(target_state(&kept), target_state(&fresh), "{:?}", c.family);

        let mut gone = m;
        gone.step(&[], &[Some(0.7)], 1_040.0, 1.0);
        assert_eq!(target_state(&gone), target_state(&fresh), "{:?}", c.family);
    }
}

/// Under `floc` the moments kept beside a lattice family are those of
/// `y − floc`.
#[test]
fn the_moments_beside_a_lattice_fit_are_of_the_distance_from_the_fixed_location() {
    let mut c = cfg(DistFamily::Normal);
    c.decay = Decay::Halflife(f64::INFINITY);
    c.resolution = Some(0.01);
    c.floc = Some(3.0);
    let mut m = DistFit::new(c).unwrap();
    let y = [4.0, 5.5, 2.0, 6.5];
    for v in y {
        m.step(&[], &[Some(v)], 1.0, 1.0);
    }
    let n = y.len() as f64;
    let mean = y.iter().map(|v| v - 3.0).sum::<f64>() / n;
    let square = y.iter().map(|v| (v - 3.0) * (v - 3.0)).sum::<f64>() / n;
    assert!((m.fit[0].mean(0) - mean).abs() < 1e-12);
    assert!((m.fit[0].raw(0) - square).abs() < 1e-12);
}

/// Composite Simpson's rule of `f` over `[a, b]`.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    let n = 2_000;
    let h = (b - a) / n as f64;
    let mid: f64 = (1..n)
        .map(|i| f(a + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 })
        .sum();
    (f(a) + f(b) + mid) * h / 3.0
}

/// Under `resolution = h` a value `v` stands for the interval `v ± h/2`: its
/// log score is the log of the fitted density's mass there, and its `pit` the
/// mean of the fitted distribution function at the two ends. Checked against
/// an integral of the density for the three families that score a lattice
/// outside `dist_fit`'s own lattice module.
#[test]
fn a_lattice_value_is_scored_by_the_mass_of_its_interval() {
    crate::dist_fit::tests::assert_nig_quadrature();
    let h = 0.5;
    let truth = [1.0, libm::log(2.0), 0.5, libm::log(1.5)];
    let nig_truth = [1.0, libm::log(2.0), 0.5, 0.5 * libm::log(1.5 * 1.5 - 0.25)];
    for family in [DistFamily::SkewT, DistFamily::JohnsonSu, DistFamily::Nig] {
        let mut c = cfg(family);
        c.decay = Decay::Halflife(f64::INFINITY);
        let mut m = DistFit::new(c).unwrap();
        let mut s = 11u64;
        for _ in 0..3_000 {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let v = match family {
                DistFamily::JohnsonSu => johnson_su::ppf(u, &truth),
                DistFamily::Nig => nig::ppf(u, &nig_truth),
                _ => {
                    let z = crate::special::ndtri(u);
                    1.0 + 0.5 * z + 0.3 * z * z.abs()
                }
            };
            m.step(&[], &[Some(v)], 1.0, 1.0);
        }
        // The scores are of the fit that stands, whatever learned it: a
        // lattice fit would take far longer over these rows.
        m.cfg.resolution = Some(h);
        assert_eq!(m.withheld(0), None, "{family:?}");
        // the fitted density, and its distribution function at a point
        let density = |x: f64| -> f64 {
            match family {
                DistFamily::JohnsonSu => {
                    libm::exp(johnson_su::log_density(x, &m.jsu_natural(0).unwrap()))
                }
                DistFamily::Nig => libm::exp(nig::log_density(x, &m.nig_natural(0).unwrap())),
                _ => {
                    let (loc, scale, eta, lam) = m.skewt[0].params().unwrap();
                    let sh = skew_t::Shape::new(eta, lam);
                    libm::exp(sh.log_density((x - loc) / scale)) / scale
                }
            }
        };
        let cdf = |x: f64| -> f64 {
            match family {
                DistFamily::JohnsonSu => johnson_su::cdf(x, &m.jsu_natural(0).unwrap()),
                DistFamily::Nig => nig::cdf(x, &m.nig_natural(0).unwrap()),
                _ => {
                    let (loc, scale, eta, lam) = m.skewt[0].params().unwrap();
                    skew_t::Shape::new(eta, lam).cdf((x - loc) / scale)
                }
            }
        };
        let per = m.cfg().slots();
        for v in [-1.0, 1.0, 3.5] {
            let step = m.predict_with(&[], &[Some(v)], 1.0);
            let mass = simpson(density, v - h / 2.0, v + h / 2.0);
            let pit = (cdf(v - h / 2.0) + cdf(v + h / 2.0)) / 2.0;
            let (got_pit, got_ls) = (step.pred[per - 2], step.pred[per - 1]);
            assert!(
                (got_pit - pit).abs() < 1e-7,
                "{family:?} {v}: {got_pit} {pit}"
            );
            assert!(
                (got_ls - libm::log(mass)).abs() < 1e-6,
                "{family:?} {v}: {got_ls} {}",
                libm::log(mass)
            );
        }
        if family == DistFamily::SkewT {
            // So far out that the interval is a sliver of its own tail: the
            // mass is the density times `h` there, and the score comes from
            // the density, not from the difference of two distribution
            // functions.
            for v in [-1e5, 1e5] {
                let got = m.predict_with(&[], &[Some(v)], 1.0).pred[per - 1];
                let want = libm::log(h) + libm::log(density(v));
                assert!((got - want).abs() < 1e-6, "{v}: {got} {want}");
            }
        }
    }
}

/// A two-target fit of `family`, with a lattice where `resolution` is set.
fn built(family: DistFamily, resolution: Option<f64>) -> DistFit {
    let mut c = cfg(family);
    c.n_targets = 2;
    c.resolution = resolution;
    DistFit::new(c).unwrap()
}

/// Each way a saved state can be out of shape is refused on its own: no one
/// fault needs a second beside it.
#[test]
fn a_state_with_any_one_part_out_of_shape_is_refused() {
    type Damage = fn(&mut DistFit);
    let cases: [(DistFamily, Option<f64>, &str, Damage); 17] = [
        (DistFamily::Normal, None, "fit length", |m| {
            m.fit.push(EwDiag::new(1))
        }),
        (DistFamily::Normal, None, "w_sum", |m| m.w_sum = -1.0),
        (DistFamily::Normal, None, "w_sum NaN", |m| {
            m.w_sum = f64::NAN
        }),
        (DistFamily::Normal, None, "moments of two columns", |m| {
            m.fit[0] = EwDiag::new(2)
        }),
        (DistFamily::StudentT, None, "t length", |m| {
            m.t.push(TFit::new())
        }),
        (DistFamily::StudentT, None, "t unsound", |m| {
            m.t[0].start_mut().need = 2.0
        }),
        (DistFamily::SkewT, None, "skewt length", |m| {
            m.skewt.push(SkewTFit::new())
        }),
        (DistFamily::SkewT, None, "skewt unsound", |m| {
            m.skewt[0].start_mut().need = 2.0
        }),
        (DistFamily::Ged, None, "ged length", |m| {
            m.ged.push(GedFit::new())
        }),
        (DistFamily::Ged, None, "ged unsound", |m| {
            m.ged[0].start_mut().need = 2.0
        }),
        (DistFamily::JohnsonSu, None, "jsu length", |m| {
            m.jsu.push(m.jsu[0].clone())
        }),
        (DistFamily::JohnsonSu, None, "jsu unsound", |m| {
            m.jsu[0].start_mut().need = 2.0
        }),
        (DistFamily::Nig, None, "nig length", |m| {
            m.nig.push(m.nig[0].clone())
        }),
        (DistFamily::Nig, None, "nig unsound", |m| {
            m.nig[0].start_mut().need = 2.0
        }),
        (DistFamily::Gamma, None, "gamma log length", |m| {
            m.gamma_log.push(EwDiag::new(1))
        }),
        (DistFamily::Gamma, None, "gamma log of two columns", |m| {
            m.gamma_log[1] = EwDiag::new(2)
        }),
        (DistFamily::Weibull, None, "fit2 length", |m| {
            m.fit2.push(Fit2::new())
        }),
    ];
    for (family, resolution, what, damage) in cases {
        let mut m = built(family, resolution);
        assert!(DistFit::restore(&m.state()).is_ok(), "{family:?} {what}");
        damage(&mut m);
        assert!(DistFit::restore(&m.state()).is_err(), "{family:?} {what}");
    }
    for (family, resolution) in [
        (DistFamily::Normal, Some(0.1)),
        (DistFamily::Weibull, None),
        (DistFamily::Weibull, Some(0.1)),
    ] {
        let mut m = built(family, resolution);
        assert!(DistFit::restore(&m.state()).is_ok(), "{family:?} fit2");
        m.fit2[1].start_mut().need = 2.0;
        assert!(
            DistFit::restore(&m.state()).is_err(),
            "{family:?} fit2 unsound"
        );
    }
}

/// `predict` reports what a read with no row reports, and the model names as
/// many targets as it was given.
#[test]
fn predict_is_the_read_with_no_row_and_the_targets_are_counted() {
    let mut m = built(DistFamily::Normal, None);
    for v in [1.0, 2.0, 4.0] {
        m.step(&[], &[Some(v), Some(v)], 0.0, 1.0);
    }
    assert_eq!(m.n_targets(), 2);
    let step = OnlineModel::predict(&m, &[], 1.0);
    let read = m.predict_with(&[], &[], 1.0);
    assert_eq!(step.pred.len(), m.n_outputs());
    let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(same(&step.pred, &read.pred));
}

/// The normal family's location is the mean rounded to a double. The mean of
/// `1` and `1 + 2⁻⁵²` is halfway between them, `1 + 2⁻⁵³`, which rounds to
/// the even one, `1`; the part that `1` leaves out is half a step above it, so
/// taking it the other way reads the double below `1`.
#[test]
fn the_location_is_the_mean_rounded_to_a_double() {
    let mut c = cfg(DistFamily::Normal);
    c.decay = Decay::Halflife(f64::INFINITY);
    let mut m = DistFit::new(c).unwrap();
    for v in [1.0, 1.0 + f64::EPSILON] {
        m.step(&[], &[Some(v)], 1.0, 1.0);
    }
    assert_eq!(m.params(0).0, 1.0);
}

/// The group's cap, lowered while a start still buffers its rows, holds
/// every family's buffer to the rows its share now holds, and the bytes held
/// count each buffered row.
#[test]
fn a_lowered_cap_holds_every_familys_start_buffer_to_its_rows() {
    let more = [DistFamily::JohnsonSu, DistFamily::Nig, DistFamily::Weibull];
    for c in likelihood_cfgs().into_iter().chain(more.map(cfg)) {
        let mut m = DistFit::new(c.clone()).unwrap();
        let (fixed, _) = m.held_state().unwrap();
        // Six equal values pin no scale, so the start keeps them all.
        for _ in 0..6 {
            m.step(&[], &[Some(1.0)], 1.0, 1.0);
        }
        let (held, _) = m.held_state().unwrap();
        assert_eq!(
            held,
            fixed + 6 * start::ROW_BYTES,
            "{:?} {:?}",
            c.family,
            c.resolution
        );
        m.set_state_cap(Some(fixed + 3 * start::ROW_BYTES));
        let (held, cap) = m.held_state().unwrap();
        assert_eq!(
            (held, cap),
            (fixed + 3 * start::ROW_BYTES, fixed + 3 * start::ROW_BYTES),
            "{:?} {:?}",
            c.family,
            c.resolution
        );
    }
}
