//! Tests for surviving mutants of `dist_fit`'s row and report paths.

use super::*;

/// A seeded uniform stream on `(0, 1)`.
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

fn cfg(family: DistFamily, floc: Option<f64>, resolution: Option<f64>) -> DistFitCfg {
    DistFitCfg {
        n_targets: 1,
        family,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        quantiles: vec![0.1, 0.8],
        es_levels: vec![0.15],
        floc,
        max_state_bytes: None,
        resolution,
    }
}

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: {got} vs {want}"
    );
}

/// The regularized lower incomplete gamma `P(a, x)` by its series
/// `x^a e^-x / Γ(a+1) Σ xⁿ / ((a+1)…(a+n))`, independent of the library's.
fn lower_gamma(a: f64, x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..2000 {
        term *= x / (a + n as f64);
        sum += term;
        if term < 1e-18 * sum {
            break;
        }
    }
    (a * libm::log(x) - x - libm::lgamma(a + 1.0)).exp() * sum
}

fn normal_cdf(z: f64) -> f64 {
    crate::special::norm_cdf(z)
}

fn fitted(c: DistFitCfg, ys: &[f64]) -> DistFit {
    let mut m = DistFit::new(c).unwrap();
    for &y in ys {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.withheld(0), None, "{:?}", m.cfg.family);
    m
}

/// The lognormal's report, with a location `floc` that is not 0, is the
/// closed form of the distribution shifted by `floc`: quantiles
/// `floc + exp(μ + sΦ⁻¹(p))`, shortfall `floc + e^{μ+s²/2} Φ(Φ⁻¹(α) − s)/α`,
/// `pit` and log score of `y − floc`.
#[test]
fn a_lognormals_report_at_a_location_is_the_shifted_closed_form() {
    let floc = 1.25;
    let ys: Vec<f64> = uniforms(80, 3)
        .into_iter()
        .map(|u| floc + (0.4 + 0.7 * crate::special::ndtri(u)).exp())
        .collect();
    let m = fitted(cfg(DistFamily::Lognormal, Some(floc), None), &ys);
    let v = 2.9;
    let p = m.predict_with(&[], &[Some(v)], 0.0).pred;
    let (loc, scale, s) = (p[0], p[1], p[2]);
    assert_eq!(loc, floc);
    let mu = scale.ln();
    for (slot, q) in [(3, 0.1), (4, 0.8)] {
        close(
            p[slot],
            floc + (mu + s * crate::special::ndtri(q)).exp(),
            1e-12,
            "quantile",
        );
    }
    let za = crate::special::ndtri(0.15);
    close(
        p[5],
        floc + (mu + 0.5 * s * s).exp() * normal_cdf(za - s) / 0.15,
        1e-12,
        "shortfall",
    );
    let x = v - floc;
    let z = (x.ln() - mu) / s;
    close(p[6], normal_cdf(z), 1e-12, "pit");
    close(
        p[7],
        -x.ln() - s.ln() - 0.5 * (std::f64::consts::TAU).ln() - 0.5 * z * z,
        1e-12,
        "log score",
    );
}

/// The gamma's report at a location: the quantile `q` has `P(a, (q − floc)/θ)
/// = p`, the shortfall is `floc + aθ P(a+1, (q_α − floc)/θ)/α`, `pit` is
/// `P(a, (y − floc)/θ)` and the log score the density of `y − floc`.
#[test]
fn a_gammas_report_at_a_location_is_the_shifted_distribution() {
    let floc = 1.25;
    let ys: Vec<f64> = uniforms(80, 5)
        .into_iter()
        .map(|u| floc - 2.0 * (1.0 - u).ln() + 0.3)
        .collect();
    let m = fitted(cfg(DistFamily::Gamma, Some(floc), None), &ys);
    let v = 3.7;
    let p = m.predict_with(&[], &[Some(v)], 0.0).pred;
    let (scale, a) = (p[1], p[2]);
    assert_eq!(p[0], floc);
    for (slot, q) in [(3, 0.1), (4, 0.8)] {
        close(
            lower_gamma(a, (p[slot] - floc) / scale),
            q,
            1e-10,
            "quantile",
        );
    }
    let xa = (p[3] - floc) / scale;
    let q15 = {
        // The shortfall's own level: bisect P(a, x) = 0.15.
        let (mut lo, mut hi) = (0.0, 100.0);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if lower_gamma(a, mid) < 0.15 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    assert!(q15 > xa);
    close(
        p[5],
        floc + a * scale * lower_gamma(a + 1.0, q15) / 0.15,
        1e-9,
        "shortfall",
    );
    let x = v - floc;
    close(p[6], lower_gamma(a, x / scale), 1e-10, "pit");
    close(
        p[7],
        (a - 1.0) * (x / scale).ln() - x / scale - scale.ln() - libm::lgamma(a),
        1e-10,
        "log score",
    );
}

/// The Weibull's report at a location: the closed form of `weibull_min`
/// shifted by `floc`, the shortfall `floc + θ Γ(1 + 1/c) P(1 + 1/c, t)/α`
/// with `t = −ln(1 − α)`.
#[test]
fn a_weibulls_report_at_a_location_is_the_shifted_closed_form() {
    let floc = 1.25;
    let ys: Vec<f64> = uniforms(120, 7)
        .into_iter()
        .map(|u| floc + 2.5 * (-(1.0 - u).ln()).powf(1.0 / 1.7))
        .collect();
    let m = fitted(cfg(DistFamily::Weibull, Some(floc), None), &ys);
    let v = 3.9;
    let p = m.predict_with(&[], &[Some(v)], 0.0).pred;
    let (scale, c) = (p[1], p[2]);
    assert_eq!(p[0], floc);
    for (slot, q) in [(3, 0.1), (4, 0.8)] {
        close(
            p[slot],
            floc + scale * (-(1.0f64 - q).ln()).powf(1.0 / c),
            1e-12,
            "quantile",
        );
    }
    let t = -(1.0f64 - 0.15).ln();
    let a = 1.0 + 1.0 / c;
    close(
        p[5],
        floc + scale * libm::tgamma(a) * lower_gamma(a, t) / 0.15,
        1e-10,
        "shortfall",
    );
    let x = v - floc;
    close(p[6], -(-(x / scale).powf(c)).exp_m1(), 1e-12, "pit");
    close(
        p[7],
        (c / scale).ln() + (c - 1.0) * (x / scale).ln() - (x / scale).powf(c),
        1e-12,
        "log score",
    );
}

/// A family on the real line, fitted continuously and at a lattice step
/// `h`: `pit` and the log score of a value `v` are `F(v)` and `ln f(v)`
/// without a step, and the mid-PIT `½(F(v − h/2) + F(v + h/2))` with
/// `ln(F(v + h/2) − F(v − h/2))` at one. `F` and `ln f` are the family's at
/// the fit the row reports.
fn check_scores(
    family: DistFamily,
    resolution: Option<f64>,
    draw: impl Fn(f64) -> f64,
    rows: usize,
    cdf: impl Fn(&DistFit, &[f64], f64) -> f64,
    log_f: impl Fn(&DistFit, &[f64], f64) -> f64,
) {
    let ys: Vec<f64> = uniforms(rows, 11)
        .into_iter()
        .map(|u| {
            let y = draw(u);
            resolution.map_or(y, |h| h * (y / h).round())
        })
        .collect();
    let m = fitted(cfg(family, None, resolution), &ys);
    let loc = m.params(0).0;
    for v in [loc + 1.7, loc - 2.9] {
        let p = m.predict_with(&[], &[Some(v)], 0.0).pred;
        let (pit, ls) = (p[p.len() - 2], p[p.len() - 1]);
        match resolution {
            Some(h) => {
                let (lo, hi) = (cdf(&m, &p, v - 0.5 * h), cdf(&m, &p, v + 0.5 * h));
                close(pit, 0.5 * (lo + hi), 1e-9, "mid-pit");
                close(ls, (hi - lo).ln(), 1e-7, "interval log score");
            }
            None => {
                close(pit, cdf(&m, &p, v), 1e-9, "pit");
                close(ls, log_f(&m, &p, v), 1e-9, "log score");
            }
        }
    }
}

/// The step of the lattice tests: neither 1 nor 2, so no other way of
/// forming half a step gives the same number.
const H: f64 = 0.7;

/// A step so fine against the data's scale that a bin's two distribution
/// values agree to seven digits: the bin's probability is then the density's
/// integral over it, not their difference.
const FINE: f64 = 1e-7;

fn mixed(u: f64) -> f64 {
    1.3 + 2.4 * crate::special::ndtri(u)
}

#[test]
fn the_normals_pit_and_log_score_are_its_cdf_and_density() {
    for res in [None, Some(H), Some(FINE)] {
        check_scores(
            DistFamily::Normal,
            res,
            mixed,
            60,
            |_, p, v| normal_cdf((v - p[0]) / p[1]),
            |_, p, v| {
                let z = (v - p[0]) / p[1];
                -p[1].ln() - 0.5 * (std::f64::consts::TAU).ln() - 0.5 * z * z
            },
        );
    }
}

#[test]
fn the_ts_pit_and_log_score_are_its_cdf_and_density() {
    for res in [None, Some(H), Some(FINE)] {
        check_scores(
            DistFamily::StudentT,
            res,
            |u| 1.3 + 2.4 * student_t::ppf(u, 0.25),
            400,
            |_, p, v| student_t::cdf_sf((v - p[0]) / p[1], 1.0 / p[2]).0,
            |_, p, v| {
                let (nu, s) = (p[2], p[1]);
                let z = (v - p[0]) / s;
                libm::lgamma(0.5 * (nu + 1.0))
                    - libm::lgamma(0.5 * nu)
                    - 0.5 * (nu * std::f64::consts::PI).ln()
                    - 0.5 * (nu + 1.0) * (z * z / nu).ln_1p()
                    - s.ln()
            },
        );
    }
}

#[test]
fn the_skewed_ts_pit_and_log_score_are_its_cdf_and_density() {
    let shape = |p: &[f64]| skew_t::Shape::new(1.0 / p[2], p[3]);
    for res in [None, Some(H), Some(FINE)] {
        check_scores(
            DistFamily::SkewT,
            res,
            |u| 1.3 + 2.4 * skew_t::Shape::new(0.2, 0.3).ppf(u),
            600,
            |_, p, v| shape(p).cdf_sf((v - p[0]) / p[1]).0,
            |_, p, v| shape(p).log_density((v - p[0]) / p[1]) - p[1].ln(),
        );
    }
}

#[test]
fn the_geds_pit_and_log_score_are_its_cdf_and_density() {
    for res in [None, Some(H), Some(FINE)] {
        check_scores(
            DistFamily::Ged,
            res,
            |u| 1.3 + 2.4 * ged::ppf(u, 1.2),
            500,
            |_, p, v| ged::cdf_sf((v - p[0]) / p[1], p[2]).0,
            |_, p, v| ged::log_density((v - p[0]) / p[1], p[2]) - p[1].ln(),
        );
    }
}

/// Johnson's SU is `Z = γ + δ asinh((y − ξ)/λ)` standard normal, with `ξ`
/// and `λ` the report's `loc` and `scale`.
#[test]
fn the_johnson_sus_pit_and_log_score_are_its_cdf_and_density() {
    let z = |p: &[f64], v: f64| p[2] + p[3] * ((v - p[0]) / p[1]).asinh();
    for res in [None, Some(H), Some(FINE)] {
        check_scores(
            DistFamily::JohnsonSu,
            res,
            |u| johnson_su::ppf(u, &[1.3, 2.4f64.ln(), 0.5, 1.5f64.ln()]),
            600,
            |_, p, v| normal_cdf(z(p, v)),
            |_, p, v| {
                let x = (v - p[0]) / p[1];
                (p[3] / p[1]).ln()
                    - 0.5 * (x * x).ln_1p()
                    - 0.5 * (std::f64::consts::TAU).ln()
                    - 0.5 * z(p, v) * z(p, v)
            },
        );
    }
}

#[test]
fn the_nigs_pit_and_log_score_are_its_cdf_and_density() {
    for res in [None, Some(H), Some(FINE)] {
        check_scores(
            DistFamily::Nig,
            res,
            |u| 1.3 + 2.4 * student_t::ppf(u, 0.25),
            500,
            |m, _, v| nig::cdf_sf(v, &m.nig_natural(0).unwrap()).0,
            |m, _, v| nig::log_density(v, &m.nig_natural(0).unwrap()),
        );
    }
}

/// A NIG's quantiles and shortfalls report whichever of the two the
/// configuration names, not only where it names both.
#[test]
fn a_nig_reports_its_quantiles_or_its_shortfalls_alone() {
    let ys: Vec<f64> = uniforms(500, 11)
        .into_iter()
        .map(|u| 1.3 + 2.4 * student_t::ppf(u, 0.25))
        .collect();
    let both = fitted(cfg(DistFamily::Nig, None, None), &ys);
    let want = both.predict_with(&[], &[None], 0.0).pred;
    for (quantiles, es_levels, slot) in [(vec![0.1, 0.8], vec![], 4..6), (vec![], vec![0.15], 6..7)]
    {
        let mut c = cfg(DistFamily::Nig, None, None);
        c.quantiles = quantiles;
        c.es_levels = es_levels;
        let got = fitted(c, &ys).predict_with(&[], &[None], 0.0).pred;
        let got_levels = &got[4..got.len() - 2];
        assert!(got_levels.iter().all(|v| v.is_finite()), "{got:?}");
        for (g, w) in got_levels.iter().zip(&want[slot.clone()]) {
            assert_eq!(g.to_bits(), w.to_bits());
        }
    }
}

/// `weibull_c`, `gamma_a` and `params` of a gamma whose scale underflows to
/// 0: there is no gamma to report, its scale being no positive number.
#[test]
fn a_gamma_scale_that_underflows_to_0_is_no_fit() {
    let mut m = DistFit::new(cfg(DistFamily::Gamma, None, None)).unwrap();
    // Two values two and four of the smallest subnormal: mean three of it,
    // shape about 8.7, and a scale of a third of it, which rounds to 0.
    for y in [f64::from_bits(2), f64::from_bits(4)] {
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.gamma_a(0), None);
    assert!(m.params(0).1.is_nan());
}

/// The families whose history is reset where the decay has aged it below the
/// smallest normal double.
const RESET: [DistFamily; 7] = [
    DistFamily::Normal,
    DistFamily::Lognormal,
    DistFamily::Gamma,
    DistFamily::SkewT,
    DistFamily::Ged,
    DistFamily::JohnsonSu,
    DistFamily::Nig,
];

fn halving(family: DistFamily) -> DistFitCfg {
    let mut c = cfg(family, None, None);
    c.decay = Decay::Halflife(1.0);
    c
}

/// The per-target state, without the model's total weight.
fn same_target_state(a: &DistFit, b: &DistFit) -> bool {
    a.fit == b.fit
        && a.gamma_log == b.gamma_log
        && a.skewt == b.skewt
        && a.ged == b.ged
        && a.jsu == b.jsu
        && a.nig == b.nig
}

/// A history the decay has aged below the smallest normal double is
/// forgotten outright, so the row after the gap starts the fit afresh, to
/// the bit, however far it lies from the history.
#[test]
fn a_history_aged_to_nothing_is_forgotten_before_the_next_row() {
    for family in RESET {
        let mut old = DistFit::new(halving(family)).unwrap();
        for y in [1.0, 3.0, 4.0] {
            old.step(&[], &[Some(y)], 1.0, 1.0);
        }
        // 3 half-lives of 2^-1060 is well below the smallest normal double
        // and above 0.
        old.step(&[], &[Some(1e10)], 1060.0, 1.0);
        let mut fresh = DistFit::new(halving(family)).unwrap();
        fresh.step(&[], &[Some(1e10)], 0.0, 1.0);
        assert!(same_target_state(&old, &fresh), "{family:?}");
    }
}

/// At exactly the smallest normal double the history is kept: the decayed
/// weight 2^-1022 times a weight of 1 is it, and the next row's variance
/// includes the step from the old value.
#[test]
fn a_history_at_the_smallest_normal_double_is_kept() {
    assert_eq!(
        Decay::Halflife(1.0).portable_factor(1022.0),
        f64::MIN_POSITIVE
    );
    for family in RESET {
        let mut m = DistFit::new(halving(family)).unwrap();
        m.step(&[], &[Some(1.0)], 1.0, 1.0);
        m.step(&[], &[Some(1e10)], 1022.0, 1.0);
        assert!(m.fit[0].var(0) > 0.0, "{family:?}");
        if family == DistFamily::Gamma {
            assert!(m.gamma_log[0].var(0) > 0.0);
        }
    }
}

/// The decayed weight is the product of the factor and the history's weight,
/// not their quotient: a history of weight 100 aged by 2^-1019 is still a
/// normal double and is kept, and one of weight 1/1024 aged by 2^-1014 is not.
#[test]
fn the_forgetting_reads_the_decayed_weight_not_the_factor_over_the_weight() {
    for family in RESET {
        let mut m = DistFit::new(halving(family)).unwrap();
        m.step(&[], &[Some(1.0)], 1.0, 100.0);
        m.step(&[], &[Some(1e10)], 1019.0, 1.0);
        assert!(m.fit[0].var(0) > 0.0, "{family:?}: a weight of 100 is kept");

        let mut old = DistFit::new(halving(family)).unwrap();
        old.step(&[], &[Some(1.0)], 1.0, 1.0 / 1024.0);
        old.step(&[], &[Some(1e10)], 1014.0, 1.0);
        let mut fresh = DistFit::new(halving(family)).unwrap();
        fresh.step(&[], &[Some(1e10)], 0.0, 1.0);
        assert!(
            same_target_state(&old, &fresh),
            "{family:?}: 2^-1024 is not"
        );
    }
}

/// Under a positive family a value at `floc` or below is not learned
/// (`takes`): the fit is that of the stream with the target absent.
#[test]
fn a_value_at_floc_is_not_learned_by_a_continuous_positive_family() {
    for family in [DistFamily::Lognormal, DistFamily::Gamma] {
        let mut a = DistFit::new(cfg(family, Some(1.25), None)).unwrap();
        let mut b = a.clone();
        for y in [2.0, 3.5, 2.6] {
            a.step(&[], &[Some(y)], 1.0, 1.0);
            b.step(&[], &[Some(y)], 1.0, 1.0);
        }
        a.step(&[], &[Some(1.25)], 1.0, 1.0);
        b.step(&[], &[None], 1.0, 1.0);
        assert_eq!(a, b, "{family:?}");
        assert!(a.params(0).1.is_finite(), "{family:?}");
    }
}

/// A row of weight 0 leaves every family fitted by likelihood as the row's
/// decay alone does, before and after its start.
#[test]
fn a_zero_weight_row_leaves_a_likelihood_fit_as_an_absent_row_does() {
    for family in [DistFamily::Ged, DistFamily::JohnsonSu, DistFamily::Nig] {
        for rows in [6, 500] {
            let mut a = DistFit::new(cfg(family, None, None)).unwrap();
            for u in uniforms(rows, 11) {
                a.step(&[], &[Some(1.3 + 2.4 * student_t::ppf(u, 0.25))], 1.0, 1.0);
            }
            let mut b = a.clone();
            a.step(&[], &[Some(40.0)], 0.0, 0.0);
            b.step(&[], &[None], 0.0, 0.0);
            assert_eq!(a, b, "{family:?} after {rows} rows");
        }
    }
}

/// Under a fixed location the loc and scale of a row whose shape is not yet
/// told from the normal's are `floc` and the root of the raw second moment
/// about it. The GED reports so once it has started (on normal data, its
/// shape near 2), the four-parameter families at once.
#[test]
fn an_unidentified_shape_under_floc_reports_the_scale_about_it() {
    let floc = 1.5;
    for family in [DistFamily::Ged, DistFamily::JohnsonSu, DistFamily::Nig] {
        let ys: Vec<f64> = uniforms(if family == DistFamily::Ged { 80 } else { 6 }, 19)
            .into_iter()
            .map(|u| floc + 2.0 * crate::special::ndtri(u))
            .collect();
        let want =
            (ys.iter().map(|y| (y - floc) * (y - floc)).sum::<f64>() / ys.len() as f64).sqrt();
        let mut m = DistFit::new(cfg(family, Some(floc), None)).unwrap();
        for &y in &ys {
            m.step(&[], &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(
            m.withheld(0),
            Some(DistWithheld::ShapeUnidentified),
            "{family:?}"
        );
        let p = m.predict_with(&[], &[None], 0.0).pred;
        assert_eq!(p[0], floc, "{family:?}");
        close(p[1], want, 1e-12, "scale");
    }
}

/// A saved state with a field of one likelihood fit set out of bounds is
/// refused, whichever family holds it.
fn damaged(m: &DistFit, path: &[&str], with: rmpv::Value) -> State {
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let mut v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    let mut at = &mut v;
    for key in path {
        at = match at {
            rmpv::Value::Map(fields) => {
                &mut fields
                    .iter_mut()
                    .find(|(k, _)| k.as_str() == Some(key))
                    .unwrap_or_else(|| panic!("no {key}"))
                    .1
            }
            rmpv::Value::Array(items) => &mut items[key.parse::<usize>().unwrap()],
            other => panic!("cannot walk into {other}"),
        };
    }
    *at = with;
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rmp_serde::from_slice(&out).unwrap()
}

/// Each two-parameter arm (the lattice normal, lognormal and gamma, and the
/// Weibull both ways) checks its fit on restore: a negative trusted weight
/// is refused, and the undamaged state loads.
#[test]
fn a_damaged_two_parameter_fit_is_refused_by_every_family_that_holds_one() {
    for (family, res) in [
        (DistFamily::Normal, Some(H)),
        (DistFamily::Lognormal, Some(H)),
        (DistFamily::Gamma, Some(H)),
        (DistFamily::Weibull, None),
        (DistFamily::Weibull, Some(H)),
    ] {
        let mut m = DistFit::new(cfg(family, None, res)).unwrap();
        for u in uniforms(120, 7) {
            let y = 2.5 * (-(1.0 - u).ln()).powf(1.0 / 1.7) + 0.1;
            let y = res.map_or(y, |h| h * (y / h).round().max(1.0));
            m.step(&[], &[Some(y)], 1.0, 1.0);
        }
        assert!(m.fit2[0].started(), "{family:?} {res:?}");
        assert!(DistFit::restore(&m.state()).is_ok(), "{family:?} {res:?}");
        let bad = damaged(
            &m,
            &["model", "DistFit", "fit2", "0", "fit", "w_t"],
            rmpv::Value::F64(-1.0),
        );
        assert!(DistFit::restore(&bad).is_err(), "{family:?} {res:?}");
    }
}

/// The model's total weight is finite and not negative.
#[test]
fn a_total_weight_that_is_not_one_is_refused() {
    let mut m = DistFit::new(cfg(DistFamily::Normal, None, None)).unwrap();
    m.step(&[], &[Some(1.0)], 1.0, 1.0);
    for bad in [-1.0, f64::INFINITY] {
        let mut b = m.clone();
        b.w_sum = bad;
        assert!(DistFit::restore(&b.state()).is_err(), "{bad}");
    }
}

/// A Johnson SU fit out of bounds is refused, its vector at the right length.
#[test]
fn a_damaged_johnson_su_fit_is_refused() {
    let mut m = DistFit::new(cfg(DistFamily::JohnsonSu, None, None)).unwrap();
    for u in uniforms(600, 11) {
        let y = johnson_su::ppf(u, &[1.3, 2.4f64.ln(), 0.5, 1.5f64.ln()]);
        m.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.jsu[0].started());
    assert!(DistFit::restore(&m.state()).is_ok());
    let bad = damaged(
        &m,
        &["model", "DistFit", "jsu", "0", "fit", "w_t"],
        rmpv::Value::F64(-1.0),
    );
    assert!(DistFit::restore(&bad).is_err());
}
