//! Single steps of the filter, held on values set by hand: which slots the
//! re-map carries, what a re-opened slot and a zero prior leave, the fast
//! path's bound on the covariance, and a loaded state's tied-instant marks.

use super::*;

fn filter(standardize: bool, k_feat: usize) -> Kalman {
    let mut c = cfg(k_feat, 2, vec![10.0]);
    c.standardize = standardize;
    c.obs_var = Some(1.0);
    let mut m = Kalman::new(c).unwrap();
    let mut s = 5u64;
    for t in 0..20 {
        let x: Vec<f64> = (0..k_feat).map(|_| lcg(&mut s)).collect();
        let y = [Some(lcg(&mut s)), Some(lcg(&mut s))];
        m.step(&x, &y, if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    m
}

/// A slot whose map, coefficients and variances are all 1 is carried; a
/// factor or shift past the limit, or a coefficient or variance that would
/// overflow once mapped, is not. In the square-root form the variance's part
/// is the factor's column `i` below the diagonal.
#[test]
fn a_slot_is_carried_only_while_its_mapped_numbers_stay_finite() {
    let k = 4;
    let i = 2;
    for factor in [false, true] {
        let base = {
            let mut m = filter(true, k - 1);
            m.form = if factor {
                CovarianceForm::SquareRoot
            } else {
                CovarianceForm::Covariance
            };
            m.map_a = vec![1.0; k];
            m.map_c = vec![0.0; k];
            m.beta = vec![vec![1.0; k]; 2];
            m.p = vec![vec![1.0; k * k]; 2];
            m
        };
        assert!(base.carries(i), "{factor}");
        let with = |f: &dyn Fn(&mut Kalman)| {
            let mut m = base.clone();
            f(&mut m);
            m.carries(i)
        };
        // A coefficient that overflows under the map, and one that does not
        // although `b + a` and `b / a` would.
        assert!(!with(&|m| {
            m.map_a[i] = 100.0;
            m.beta[1][i] = 1e307;
        }));
        assert!(with(&|m| {
            m.map_a[i] = 0.01;
            m.beta[1][i] = 1e307;
        }));
        let at = if factor { (k - 1) * k + i } else { i * k + i };
        assert!(!with(&|m| {
            m.map_a[i] = 100.0;
            m.p[1][at] = if factor { 1e307 } else { 1e305 };
        }));
        assert!(with(&|m| {
            m.map_a[i] = 0.01;
            m.p[1][at] = 1e307;
        }));
    }
}

/// Re-opening a slot zeroes its row and column of the covariance (its row of
/// the factor, in the square-root form) and no other number.
#[test]
fn a_reopened_slot_zeroes_its_own_entries_only() {
    let k = 4;
    let i = 2;
    for factor in [false, true] {
        let mut m = filter(true, k - 1);
        m.form = if factor {
            CovarianceForm::SquareRoot
        } else {
            CovarianceForm::Covariance
        };
        m.p = vec![vec![1.0; k * k]; 2];
        m.reopen_slot(i);
        for p in &m.p {
            for r in 0..k {
                for c in 0..k {
                    let zeroed = if factor {
                        c == i && r >= i
                    } else {
                        r == i || c == i
                    };
                    assert_eq!(
                        p[r * k + c],
                        if zeroed { 0.0 } else { 1.0 },
                        "{factor} {r} {c}"
                    );
                }
            }
        }
    }
}

/// One coefficient that overflows under the map is enough to refuse the whole
/// re-map, whatever the covariances say.
#[test]
fn a_remap_that_overflows_a_coefficient_moves_nothing() {
    let k = 3;
    for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
        let mut m = filter(true, k - 1);
        m.form = form;
        m.map_a = vec![1.0, 100.0, 1.0];
        m.map_c = vec![0.0; k];
        m.beta[0][1] = 1e307;
        m.ubuf = vec![vec![0.0; k]; 2];
        let (beta, p) = (m.beta.clone(), m.p.clone());
        assert!(!m.remap(), "{form:?}");
        assert_eq!((m.beta.clone(), m.p.clone()), (beta, p), "{form:?}");
    }
}

/// A prior variance of 0 (a noise of 0) sizes nothing: no slot goes live.
#[test]
fn a_zero_prior_variance_sizes_no_slot() {
    let mut c = cfg(2, 1, vec![10.0]);
    c.obs_var = Some(1.0);
    for standardize in [false, true] {
        c.standardize = standardize;
        let mut m = Kalman::new(c.clone()).unwrap();
        assert!(
            !m.size_slots_as::<false>(0, 0.0, true, false),
            "{standardize}"
        );
        assert!(m.live.iter().all(|l| !l), "{standardize}: {:?}", m.live);
    }
}

/// The same once rows have made the scales usable: a prior variance that
/// underflows to 0 marks no slot live, and one that does not marks them all.
#[test]
fn a_prior_variance_that_underflows_sizes_no_slot() {
    for (tiny, sized) in [(1e-200, false), (1e-100, true)] {
        let mut c = cfg(2, 1, vec![10.0]);
        c.p0 = tiny;
        c.obs_var = Some(tiny);
        let mut m = Kalman::new(c).unwrap();
        let mut s = 3u64;
        for t in 0..6 {
            let x = [lcg(&mut s), lcg(&mut s)];
            m.step(&x, &[Some(x[0])], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert_eq!(m.live, vec![sized; 3], "{tiny}");
    }
}

/// No row's weight, no first noise: the mean square of the innovations is read
/// only for a row that teaches.
#[test]
fn a_weightless_row_gives_the_shared_noise_no_scale() {
    let mut m = filter(true, 2);
    m.zb = vec![0.0; 2];
    assert!(m.shared_first_noise(&[Some(3.0), Some(1.0)], 1.0) > 0.0);
    assert_eq!(m.shared_first_noise(&[Some(3.0), Some(1.0)], 0.0), 0.0);
}

/// The discount's fast path bounds `tr(P)` in current coordinates by
/// `2 (p0 + b)`, `b = (Σ c²)(Σ P_ii)`, and gives way to the exact cap when
/// that bound passes it.
#[test]
fn the_discounts_fast_path_bounds_the_shifted_trace() {
    let mut m = filter(true, 2);
    m.cfg.half_life = vec![10.0];
    let k = 3;
    let plan = |p0: f64, ps: f64, shift: f64| {
        let mut p = vec![0.0; k * k];
        p[0] = p0;
        p[k + 1] = ps;
        p[2 * k + 2] = ps;
        let a = vec![1.0; k];
        let c = vec![0.0, shift, shift];
        let (mut diag, mut scale, mut g) = (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
        m.discount_factors::<false>(
            &p,
            1.0,
            1000.0,
            &a,
            &c,
            &vec![1.0; k],
            &mut diag,
            &mut scale,
            &mut g,
        )
    };
    // `b = 200 · 20 = 4000`: past the cap, so the exact test decides.
    assert!(matches!(plan(1.0, 10.0, 10.0), DiscountPlan::Eigen));
    assert!(matches!(plan(1.0, 1.0, 1.0), DiscountPlan::Uniform(_)));
}

/// A state saved before the tied-instant marks were kept gets them from its
/// per-covariance clocks: a mark where no clock has passed since an observed
/// target's row.
#[test]
fn an_older_states_clocks_give_its_tied_instant_marks() {
    let mut c = cfg(2, 2, vec![10.0]);
    c.noise_units = true;
    c.calibrated_noise = true;
    let mut m = Kalman::new(c).unwrap();
    let mut s = 9u64;
    for t in 0..10 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let y = [Some(lcg(&mut s)), Some(lcg(&mut s))];
        m.step(&x, &y, if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let v = KalmanV4 {
        cfg: m.cfg.clone(),
        stats: m.stats.clone(),
        anchor_hi: m.anchor_hi.clone(),
        anchor_lo: m.anchor_lo.clone(),
        anchor_scale: m.anchor_scale.clone(),
        beta: m.beta.clone(),
        p: m.p.clone(),
        basis: m.basis.clone(),
        sig2: m.sig2.clone(),
        wsig: m.wsig.clone(),
        wj: m.wj.clone(),
        form: m.form,
        moments_gap: None,
        smoother: None,
        wn: m.wn.clone(),
        wr: m.wr.clone(),
        observed_at_instant: Vec::new(),
        elapsed: vec![0.0, 5.0],
        kish: Default::default(),
        gate: Default::default(),
    };
    let loaded = Kalman::try_from(v).unwrap();
    assert_eq!(loaded.observed_at_instant, vec![true, false]);
}

/// A covariance that has taken a row is not converted to another form: any
/// off-diagonal entry, or a variance below 0, says it has.
#[test]
fn a_covariance_with_any_entry_is_not_converted() {
    let k = 4;
    let convert = |at: usize, v: f64| {
        let mut m = Kalman::new(cfg(k - 1, 1, vec![10.0])).unwrap();
        m.p[0] = vec![0.0; k * k];
        m.p[0][at] = v;
        m.with_covariance_form(CovarianceForm::SquareRoot).is_ok()
    };
    assert!(convert(0, 0.0));
    assert!(!convert(k * (k - 1) + k - 2, 1.0));
    assert!(!convert(k * k - 1, -1.0));
    assert!(!convert(2 * k + 2, -1.0));
}

/// A factor is unsized when every column is 0 below the diagonal, a
/// covariance when every variance is.
#[test]
fn an_unsized_factor_has_no_entry_on_or_under_its_diagonal() {
    let k = 3;
    for r in 0..k {
        for i in 0..=r {
            let mut p = vec![0.0; k * k];
            p[r * k + i] = 1.0;
            assert!(!forms::unsized_of::<true>(&p, k), "{r} {i}");
        }
    }
    let mut upper = vec![0.0; k * k];
    upper[1] = 1.0;
    upper[2] = 1.0;
    upper[k + 2] = 1.0;
    assert!(forms::unsized_of::<true>(&upper, k));
}

/// The factor's re-map refuses a number that is not finite wherever it
/// appears: a new row 0, or any scaled entry.
#[test]
fn a_factor_remap_refuses_a_number_that_overflows() {
    let k = 3;
    let finite = |l: &[f64], a: &[f64], c: &[f64]| {
        let mut l = l.to_vec();
        let mut u = vec![0.0; k];
        forms::factor_remap(&mut l, &mut u, a, c, 1, false)
    };
    let mut l = vec![0.0; k * k];
    (0..k).for_each(|i| l[i * k + i] = 1.0);
    let ones = vec![1.0; k];
    assert!(finite(&l, &ones, &[0.0; 3]));
    // Row 0 of the new factor overflows, every entry after it being small.
    let mut row0 = l.clone();
    row0[k + 1] = 1e300;
    assert!(!finite(&row0, &ones, &[0.0, 1e300, 0.0]));
    // A scaled entry overflows, `v + a` and `v / a` staying finite.
    let mut big = l.clone();
    big[k + 1] = 1e307;
    assert!(!finite(&big, &[1.0, 100.0, 1.0], &[0.0; 3]));
    big[k + 1] = 1e307;
    assert!(finite(&big, &[1.0, 0.01, 1.0], &[0.0; 3]));
}

/// The inflation's trace is taken at the readout's weight: rows of weight 4
/// quadruple what the trace adds.
#[test]
fn the_error_inflation_is_read_at_the_readout_weight() {
    let mut c = cfg(2, 1, vec![10.0]);
    c.noise_units = true;
    c.calibrated_noise = true;
    let mut m = Kalman::new(c).unwrap();
    let mut s = 4u64;
    for t in 0..30 {
        let x = [lcg(&mut s), lcg(&mut s)];
        m.step(
            &x,
            &[Some(lcg(&mut s))],
            if t == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    let added = |m: &Kalman| {
        let mut out = Vec::new();
        assert!(crate::OnlineModel::error_inflation_into(m, &mut out));
        out[0] * out[0] - 1.0
    };
    let base = added(&m);
    assert!(base > 0.0);
    let mut heavy = m.clone();
    heavy.wj[0] = 4.0 * heavy.wr[0];
    assert_eq!(heavy.readout_weight(0, None), 4.0);
    assert!(
        (added(&heavy) / base - 4.0).abs() < 1e-9,
        "{}",
        added(&heavy) / base
    );
}

/// The readout's weight is 1 wherever the scale cannot be read: no rows, a
/// sum of 0, or a sum that is not finite.
#[test]
fn a_scale_that_cannot_be_read_is_1() {
    let mut c = cfg(2, 1, vec![10.0]);
    c.noise_units = true;
    c.calibrated_noise = true;
    let mut m = Kalman::new(c).unwrap();
    for (wj, wr) in [(0.0, 3.0), (5.0, 0.0), (f64::INFINITY, 1.0), (0.0, 0.0)] {
        m.wj[0] = wj;
        m.wr[0] = wr;
        assert_eq!(m.readout_weight(0, None), 1.0, "{wj} {wr}");
    }
    m.wj[0] = 6.0;
    m.wr[0] = 3.0;
    assert_eq!(m.readout_weight(0, None), 2.0);
}

/// A mean is held by the link's range: `[0, 1]` for the logit, from 0 up for
/// the others but the identity.
#[test]
fn a_link_holds_the_means_in_its_range() {
    let held = |link: KalmanLink, mu: f64| {
        KalmanObs {
            link,
            ..KalmanObs::default()
        }
        .holds_mean(mu)
    };
    assert!(held(KalmanLink::Logit, 0.5) && !held(KalmanLink::Logit, 1.5));
    assert!(held(KalmanLink::Log, 2.0) && !held(KalmanLink::Log, -1.0));
    assert!(held(KalmanLink::Identity, -1.0));
}

/// `predict` reads the covariance carried to the row's clock as `step` does:
/// with a process noise, in either form, a slot that is not yet sized stays
/// so, and the forecasts at the horizons are those of the step.
#[test]
fn a_prediction_carries_the_process_noise_as_a_step_does() {
    for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
        for (standardize, units) in [(true, true), (true, false), (false, true), (false, false)] {
            let mut c = cfg(3, 2, vec![30.0]);
            c.standardize = standardize;
            c.noise_units = units;
            c.obs_var = (!units).then_some(0.5);
            c.q = Some(vec![0.01, 0.02, 0.005, 0.03]);
            c.revert_half_life = vec![f64::INFINITY, 25.0, 60.0, 15.0];
            c.coef_prior = Some(vec![vec![0.1, 0.5, -0.5, 0.25]; 2]);
            c.horizons = vec![2.0, 5.0];
            c.min_weight = 0.0;
            let mut m = Kalman::new(c).unwrap().with_covariance_form(form).unwrap();
            let mut s = 71u64;
            let mut compared = 0;
            for t in 0..40 {
                // The third feature holds still for a while: its slot is unsized.
                let third = if t < 15 { 4.0 } else { lcg(&mut s) };
                let x = [lcg(&mut s), 1.0 + lcg(&mut s), third];
                let d = match t {
                    0 => 0.0,
                    _ if t % 6 == 5 => 7.0,
                    _ => 1.0,
                };
                let got = m.predict(&x, d).pred;
                let want = m.clone().step(&x, &[Some(1.0), Some(2.0)], d, 1.0).pred;
                for (a, b) in got.iter().zip(&want) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{form:?} std {standardize} units {units} row {t}: {got:?} {want:?}"
                    );
                    compared += usize::from(a.is_finite());
                }
                let y0 = 1.0 + x[0] - 0.5 * x[1] + 0.2 * lcg(&mut s);
                let y1 = (t >= 8).then(|| 2.0 - x[0] + 0.1 * lcg(&mut s));
                m.step(&x, &[Some(y0), y1], d, 1.0);
            }
            assert!(compared > 50, "{form:?} {standardize} {units}: {compared}");
        }
    }
}

/// A horizon's variance carries the covariance over the horizon with the
/// process noise, as the leverage does for a row that far ahead: `R (h + 1)`
/// with `obs_var`, `σ² (h + 1)` in units of the noise.
#[test]
fn a_horizons_variance_is_the_prior_that_far_ahead() {
    let horizons = [2.0, 5.0];
    for fit_intercept in [true, false] {
        for standardize in [true, false] {
            for units in [true, false] {
                let k = 3 + usize::from(fit_intercept);
                let mut c = cfg(3, 2, vec![30.0]);
                c.fit_intercept = fit_intercept;
                c.standardize = standardize;
                c.noise_units = units;
                c.obs_var = (!units).then_some(0.5);
                c.q = Some(vec![0.01, 0.02, 0.005, 0.03][..k].to_vec());
                c.revert_half_life = vec![f64::INFINITY, 25.0, 6.0, 15.0][..k].to_vec();
                c.horizons = horizons.to_vec();
                c.min_weight = 0.0;
                let mut m = Kalman::new(c).unwrap();
                let mut s = 72u64;
                for t in 0..40 {
                    let x = [lcg(&mut s), 1.0 + 2.0 * lcg(&mut s), 3.0 * lcg(&mut s)];
                    let y = 1.0 + x[0] - 0.5 * x[1] + 0.2 * lcg(&mut s);
                    let d = if t == 0 { 0.0 } else { 1.0 };
                    m.step(&x, &[Some(y), Some(2.0 * y)], d, 1.0);
                }
                let x = [0.7, -0.4, 2.0];
                let pred = m.predict(&x, 0.0).pred;
                for (at, &dt) in horizons.iter().enumerate() {
                    let (mut h, mut g, mut dg) = (Vec::new(), Vec::new(), Vec::new());
                    assert!(crate::OnlineModel::row_gram_leverage_into(
                        &m, &x, dt, false, &mut h, &mut g, &mut dg
                    ));
                    for j in 0..2 {
                        let got = pred[2 + j * 6 + 3 * at + 2];
                        let noise = if units { m.sig2[j] } else { 0.5 };
                        let want = noise * (h[j] + 1.0);
                        assert!(
                            (got - want).abs() <= 1e-10 * want,
                            "intercept {fit_intercept} std {standardize} units {units} \
                             horizon {dt} target {j}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
}

/// Merwe's points need `k + κ` above 0.
#[test]
fn merwes_spread_needs_k_plus_kappa_above_0() {
    let with = |kappa: f64| {
        let mut c = cfg(2, 1, Vec::new());
        c.standardize = false;
        c.obs_var = Some(1.0);
        c.q = Some(vec![0.01; 3]);
        c.obs = KalmanObs {
            link: KalmanLink::Logit,
            filter: KalmanFilter::Ukf,
            ukf_rule: UkfRule::Merwe,
            ukf_kappa: kappa,
            ..KalmanObs::default()
        };
        Kalman::new(c).is_ok()
    };
    assert!(with(0.0));
    assert!(!with(-10.0));
}

/// The clock's process noise goes on every sized slope, and on the
/// intercept only once it is no longer diffuse, in the covariance and the
/// square-root form alike.
#[test]
fn process_noise_passes_over_a_diffuse_intercept_alone() {
    for open in [true, false] {
        for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
            let mut c = cfg(2, 1, vec![10.0]);
            c.standardize = false;
            c.obs_var = Some(1.0);
            let mut m = Kalman::new(c).unwrap().with_covariance_form(form).unwrap();
            let mut s = 5u64;
            for t in 0..20 {
                let x = [lcg(&mut s), lcg(&mut s)];
                m.step(&x, &[Some(x[0])], if t == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            let before = m.covariance_now(0).into_owned();
            if form == CovarianceForm::SquareRoot {
                m.add_process_noise::<true>(0, 1.0, 1.0, open, &[true; 3]);
            } else {
                m.add_process_noise::<false>(0, 1.0, 1.0, open, &[true; 3]);
            }
            let after = m.covariance_now(0).into_owned();
            for i in 0..3 {
                for j in 0..3 {
                    let grew = after[i * 3 + j] - before[i * 3 + j];
                    let noisy = i == j && !(open && i == 0);
                    assert_eq!(grew > 1e-6, noisy, "{open} {form:?} {i} {j}: {grew}");
                    assert!(noisy || grew.abs() < 1e-12, "{open} {form:?} {i} {j}");
                }
            }
        }
    }
}
