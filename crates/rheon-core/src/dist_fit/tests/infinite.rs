//! A value past the float range is not a number, and the target's reason
//! names it `infinite` exactly then: on both sides of each way a family
//! reaches it, and on the far-out reads that stay finite.

use super::*;

/// One target of `family`, no decay, the given levels.
fn one(family: DistFamily, quantiles: Vec<f64>, es_levels: Vec<f64>) -> DistFit {
    DistFit::new(DistFitCfg {
        n_targets: 1,
        family,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        quantiles,
        es_levels,
        floc: None,
        max_state_bytes: None,
        resolution: None,
    })
    .unwrap()
}

/// Feed `ys` at weight 1, checking every row's reasons against its report
/// ([`check`]) and the step's against a read before it.
fn feed(m: &mut DistFit, ys: impl IntoIterator<Item = f64>) {
    let mut out = Step::default();
    let mut reasons = Vec::new();
    for y in ys {
        let row = [Some(y)];
        let (ahead, ahead_reasons) = read(m, &row);
        m.step_reasons_into(&[], &row, 1.0, 1.0, &mut out, &mut reasons);
        // The step reads what a predict before it reads.
        assert_eq!(bits(&out), bits(&ahead));
        assert_eq!(reasons, ahead_reasons);
        check(&out, &reasons);
    }
}

/// The report and reasons of a row of `y`, read without learning it.
fn read(m: &DistFit, y: &[Option<f64>]) -> (Step, Vec<Option<DistWithheld>>) {
    let mut reasons = Vec::new();
    let s = m.predict_reasons(y, &mut reasons);
    // The trait's predict reports the same numbers.
    assert_eq!(bits(&s), bits(&m.predict_with(&[], y, 1.0)));
    (s, reasons)
}

/// A row is a number or nothing, and `infinite` is named exactly where the
/// fit reports and a slot of it is not a number: no slot is ever infinite,
/// a target the fit reports in full has every slot a number but the row's
/// own reads where it has no target value.
fn check(out: &Step, reasons: &[Option<DistWithheld>]) {
    assert!(out.pred.iter().all(|v| !v.is_infinite()), "{:?}", out.pred);
    for (slots, r) in out
        .pred
        .chunks_exact(out.pred.len() / reasons.len())
        .zip(reasons)
    {
        match r {
            None => assert!(slots.iter().all(|v| v.is_finite()), "{slots:?}"),
            Some(DistWithheld::Infinite) => {
                assert!(slots[..2].iter().all(|v| v.is_finite()));
                assert!(slots.iter().any(|v| v.is_nan()), "{slots:?}");
            }
            Some(_) => {}
        }
    }
}

/// A symmetric tail heavier than Cauchy's: `|y|` is Pareto of index ½, so
/// the t's fit holds its tail at its bound, `df = 1`.
fn past_cauchy(n: usize, seed: u64) -> impl Iterator<Item = f64> {
    uniforms(n, seed).into_iter().map(|u| {
        let lo = u.min(1.0 - u) * 2.0;
        (u - 0.5).signum() * (1.0 / (lo * lo) - 1.0)
    })
}

/// Student's t at `df`, by its quantile.
fn t_draws(n: usize, seed: u64, df: f64) -> impl Iterator<Item = f64> {
    uniforms(n, seed)
        .into_iter()
        .map(move |u| student_t::ppf(u, 1.0 / df))
}

/// The t's lower shortfall needs a mean: at `df = 1` it is −∞, not a
/// number and named; at a `df` just above 1 it is a number on every row
/// that reports, and nothing is named.
#[test]
fn the_t_shortfall_is_infinite_at_df_1_and_a_number_above_it() {
    let mut m = one(DistFamily::StudentT, vec![0.05], vec![0.05]);
    feed(&mut m, past_cauchy(4_000, 3));
    assert_eq!(m.df(0), Some(1.0), "the tail is held at its bound");
    assert_eq!(m.withheld(0), None, "the fit itself reports");
    let (s, r) = read(&m, &[Some(0.5)]);
    assert_eq!(r, vec![Some(DistWithheld::Infinite)]);
    // loc, scale, df and the quantile report; the shortfall is not a
    // number; pit and log_score report.
    let per = m.cfg().slots();
    assert_eq!(per, 7);
    assert!(s.pred[..4].iter().all(|v| v.is_finite()), "{:?}", s.pred);
    assert!(s.pred[4].is_nan());
    assert!(s.pred[5..].iter().all(|v| v.is_finite()));
    // A target value absent: pit and log_score are not numbers for that
    // reason alone, and the shortfall still names the row.
    let (s, r) = read(&m, &[None]);
    assert_eq!(r, vec![Some(DistWithheld::Infinite)]);
    assert!(s.pred[4..].iter().all(|v| v.is_nan()));

    let mut m = one(DistFamily::StudentT, vec![0.05], vec![0.05]);
    feed(&mut m, t_draws(4_000, 5, 1.25));
    let df = m.df(0).unwrap();
    assert!(df > 1.0 && df < 1.5, "df {df}");
    assert_eq!(m.withheld(0), None);
    let (s, r) = read(&m, &[Some(0.5)]);
    assert_eq!(r, vec![None]);
    assert!(s.pred.iter().all(|v| v.is_finite()), "{:?}", s.pred);
}

/// A quantile whose computation passes the float range is not a number and
/// named; one at a level nearer the middle of the same fit is a number.
#[test]
fn a_quantile_past_the_float_range_is_infinite_and_one_inside_it_is_not() {
    for (level, named) in [(1e-300, true), (1e-100, false)] {
        let mut m = one(DistFamily::StudentT, vec![level, 0.5], vec![]);
        feed(&mut m, t_draws(4_000, 5, 1.25));
        assert_eq!(m.withheld(0), None);
        let (s, r) = read(&m, &[Some(0.5)]);
        assert_eq!(r, vec![named.then_some(DistWithheld::Infinite)], "{level}");
        assert_eq!(s.pred[3].is_nan(), named, "{:?}", s.pred);
        assert!(s.pred[4].is_finite());
    }
}

/// The normal's log density of a value so far out that `½ z²` is past the
/// float range is −∞: not a number and named. Nearer, it is a number.
#[test]
fn the_normals_log_score_far_out_is_infinite_and_nearer_it_is_not() {
    let mut m = one(DistFamily::Normal, vec![0.05], vec![0.05]);
    feed(&mut m, t_draws(500, 7, 1e9).map(|z| 1e-60 * z));
    for (y, named) in [(1e100, true), (-1e100, true), (1e80, false), (0.0, false)] {
        let (s, r) = read(&m, &[Some(y)]);
        assert_eq!(r, vec![named.then_some(DistWithheld::Infinite)], "{y}");
        assert_eq!(s.pred[5].is_nan(), named, "{y}: {:?}", s.pred);
        assert!(s.pred[4].is_finite(), "pit reports");
    }
}

/// So the GED's, `−|z|^ν`, where `ν > 2` puts it past the float range.
#[test]
fn the_geds_log_score_far_out_is_infinite_and_nearer_it_is_not() {
    let mut m = one(DistFamily::Ged, vec![0.05], vec![0.05]);
    feed(
        &mut m,
        uniforms(4_000, 17)
            .into_iter()
            .map(|u| 1e-60 * ged::ppf(u, 4.0)),
    );
    assert_eq!(m.withheld(0), None);
    let nu = m.nu(0).unwrap();
    assert!(nu > 2.5, "ν {nu}");
    for (y, named) in [(1e100, true), (1e-30, false)] {
        let (s, r) = read(&m, &[Some(y)]);
        assert_eq!(r, vec![named.then_some(DistWithheld::Infinite)], "{y}");
        assert_eq!(s.pred[6].is_nan(), named, "{y}: {:?}", s.pred);
    }
}

/// The t, the skewed t, Johnson's SU and the normal inverse Gaussian have
/// a log density far out that is a number however far: their tails fall as
/// a power or an exponential of `|z|`, not of `z²`. It reports, and nothing
/// is named, where `z²` itself is past the float range.
#[test]
fn the_heavy_tailed_log_scores_far_out_are_numbers() {
    super::assert_nig_quadrature();
    let n = 4_000;
    let tiny = 1e-60;
    let mut t = one(DistFamily::StudentT, vec![0.05], vec![0.05]);
    feed(&mut t, t_draws(n, 5, 4.0).map(|z| tiny * z));
    let sk = skew_t::Shape::new(0.2, 0.4);
    let mut skewt = one(DistFamily::SkewT, vec![0.05], vec![0.05]);
    feed(
        &mut skewt,
        uniforms(n, 9).into_iter().map(|u| tiny * sk.ppf(u)),
    );
    let jsu_truth = [0.0, libm::log(tiny), 0.5, libm::log(1.5)];
    let mut jsu = one(DistFamily::JohnsonSu, vec![0.05], vec![0.05]);
    feed(
        &mut jsu,
        uniforms(n, 13)
            .into_iter()
            .map(|u| johnson_su::ppf(u, &jsu_truth)),
    );
    let nig_truth = nig_theta(1.5, 0.5, 0.0, tiny);
    let mut nig_m = one(DistFamily::Nig, vec![0.05], vec![0.05]);
    feed(
        &mut nig_m,
        uniforms(n, 11).into_iter().map(|u| nig::ppf(u, &nig_truth)),
    );
    for (name, m) in [
        ("t", &t),
        ("skewt", &skewt),
        ("johnsonsu", &jsu),
        ("nig", &nig_m),
    ] {
        assert_eq!(m.withheld(0), None, "{name}");
        let (_, scale) = m.params(0);
        for y in [1e100, -1e100] {
            assert!(
                ((y / scale) * (y / scale)).is_infinite(),
                "{name}: z² is past the range"
            );
            let (s, r) = read(m, &[Some(y)]);
            assert_eq!(r, vec![None], "{name} at {y}: {:?}", s.pred);
            let ls = s.pred[s.pred.len() - 1];
            assert!(ls.is_finite() && ls < -1e3, "{name} at {y}: {ls}");
        }
    }
}

/// The t's log density where `z²` passes the float range is its limit
/// `ln(1 + η z²) → ln η + 2 ln|z|`, continuous with the closed form below
/// it.
#[test]
fn the_t_log_density_past_z_squared_meets_the_closed_form() {
    for eta in [1e-3, 0.2, 1.0] {
        let below = student_t::log_density(1e153, eta);
        let above = student_t::log_density(1e155, eta);
        let slope = -(1.0 + eta) / eta;
        // Two decades of |z| move ln f by 2 ln 100 · (1 + η)/(2η).
        let want = below + slope * libm::log(100.0);
        assert!(
            (above - want).abs() <= 1e-12 * want.abs(),
            "{eta}: {above} vs {want}"
        );
    }
    let z = 1e200;
    let th = [0.0, 0.0, 0.5, libm::log(1.5)];
    let u = th[2] + libm::exp(th[3]) * libm::asinh(z);
    let want = th[3] - libm::log(z) - 0.5 * u * u - 0.918_938_533_204_672_8;
    assert_eq!(johnson_su::log_density(z, &th), want);
}

/// A zero-weight row reads its reasons as any other, `infinite` included,
/// and learns nothing.
#[test]
fn a_zero_weight_row_names_infinite_and_learns_nothing() {
    let mut m = one(DistFamily::StudentT, vec![0.05], vec![0.05]);
    feed(&mut m, past_cauchy(4_000, 3));
    let before = m.clone();
    let mut out = Step::default();
    let mut reasons = Vec::new();
    m.step_reasons_into(&[], &[Some(0.5)], 1.0, 0.0, &mut out, &mut reasons);
    assert_eq!(reasons, vec![Some(DistWithheld::Infinite)]);
    assert!(out.pred[4].is_nan());
    assert_eq!(m.params(0), before.params(0));
    assert_eq!(m.df(0), before.df(0));
}

/// A row refused for its weight or for a target out of range reports as the
/// trait's step does, and names its reasons the same way: a target past the
/// input bound is read as absent, and the shortfall still names the row.
#[test]
fn a_refused_row_names_its_reasons() {
    let mut m = one(DistFamily::StudentT, vec![0.05], vec![0.05]);
    feed(&mut m, past_cauchy(4_000, 3));
    for (y, w) in [(1e200, 1.0), (0.5, f64::NAN)] {
        let row = [Some(y)];
        let mut plain = m.clone();
        let want = plain.step(&[], &row, 1.0, w);
        let mut out = Step::default();
        let mut reasons = Vec::new();
        let mut named = m.clone();
        named.step_reasons_into(&[], &row, 1.0, w, &mut out, &mut reasons);
        assert_eq!(bits(&out), bits(&want), "{y} {w}");
        assert_eq!(named, plain);
        assert_eq!(reasons, vec![Some(DistWithheld::Infinite)]);
        assert!(out.pred[4].is_nan());
    }
}
