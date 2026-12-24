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
