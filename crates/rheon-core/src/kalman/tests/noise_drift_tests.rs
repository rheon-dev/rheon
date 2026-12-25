//! The first noise a calibrated filter reads off a row, the prior's cap on a
//! variance, the bound a standardizer's drift is re-mapped past, a reopened
//! slot's intercept offset, and the map at a variance past the doubles.

use super::*;

/// A filter with `obs_var` 5 whose weights are read as the noise's, or not,
/// its target's rows of mean weight 4.
fn weighted(obs_var: Option<f64>, calibrated_noise: bool) -> Kalman {
    let mut c = cfg(2, 2, vec![10.0]);
    c.obs_var = obs_var;
    c.calibrated_noise = calibrated_noise;
    c.p0 = 3.0;
    let mut m = Kalman::new(c).unwrap();
    m.wj = vec![8.0; 2];
    m.wn = vec![2.0; 2];
    m
}

/// A row of weight `w` carries the noise over `w`, so before a target has a
/// residual variance its squared innovation times `w` is the noise: under
/// `share_p` the mean over the targets the row observes.
#[test]
fn the_first_noise_of_a_row_is_read_at_a_weight_of_1() {
    for (calibrated_noise, w) in [(true, 4.0), (false, 1.0)] {
        let mut m = weighted(Some(5.0), calibrated_noise);
        assert_eq!(m.first_noise_weight(4.0), w, "{calibrated_noise}");
        m.zb = vec![1.0, 2.0];
        // Innovations 3 and 4, of mean square 12.5.
        let noise = m.shared_first_noise(&[Some(4.0), Some(6.0)], 4.0);
        assert_eq!(noise, 12.5 * w, "{calibrated_noise}");
        assert_eq!(m.shared_first_noise(&[Some(4.0), None], 4.0), 9.0 * w);
        assert_eq!(m.shared_first_noise(&[Some(4.0), Some(6.0)], 0.0), 0.0);
    }
}

/// The cap on a variance is `p0 r / w̄` in the covariance's own units, `r`
/// the `obs_var`, else the noise in hand, else the first rows' median; with
/// none of them there is no cap.
#[test]
fn the_priors_cap_is_p0_times_the_noise_over_the_weight_scale() {
    let m = weighted(Some(5.0), true);
    assert_eq!(m.prior_cap(0, f64::NAN), 3.0 * (5.0 / 4.0));
    // Without `obs_var` and out of units of the noise no weight is read.
    let mut m = weighted(None, false);
    assert_eq!(m.prior_cap(0, 5.0), 3.0 * 5.0);
    for noise in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
        assert_eq!(m.prior_cap(0, noise), f64::INFINITY, "{noise}");
    }
    m.basis[0] = NoiseBasis {
        e2: vec![4.0; PRIOR_ROWS],
        w: vec![1.0; PRIOR_ROWS],
    };
    let first = m.basis[0].noise().unwrap();
    for noise in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
        assert_eq!(m.prior_cap(0, noise), 3.0 * first, "{noise}");
    }
    assert_eq!(m.prior_cap(0, 5.0), 3.0 * 5.0);
}

/// The moments are re-mapped once a slot's drift is past the bound of 1: a
/// scale by more than a factor of 2 either way, or a mean by more than 1 of
/// the anchor's scale; at the bound itself they stay.
#[test]
fn a_drift_at_the_bound_is_not_past_it() {
    let mut m = Kalman::new(cfg(2, 1, vec![10.0])).unwrap();
    m.live = vec![true; 3];
    let mut past = |a: f64, c: f64| {
        m.map_a = vec![1.0, a, 1.0];
        m.map_c = vec![0.0, c, 0.0];
        m.exceeds_anchor_drift()
    };
    for (a, c) in [(2.0, 0.0), (0.5, 0.0), (1.0, 1.0), (1.0, -1.0), (0.55, 0.0)] {
        assert!(!past(a, c), "{a} {c}");
    }
    for (a, c) in [
        (2.0f64.next_up(), 0.0),
        (0.5f64.next_down(), 0.0),
        (1.0, 1.0f64.next_up()),
        (1.0, -1.0f64.next_up()),
    ] {
        assert!(past(a, c), "{a} {c}");
    }
}

/// A slot opened again goes back to its prior: its own coefficient 0 in the
/// coordinates, and the intercept less the prior slope at the anchor's mean,
/// both parts of it.
#[test]
fn a_reopened_slot_takes_its_prior_slope_at_the_whole_mean() {
    let mut c = cfg(2, 1, vec![10.0]);
    c.coef_prior = Some(vec![vec![0.0, 2.0, 0.0]]);
    let mut m = Kalman::new(c).unwrap();
    m.anchor_hi = vec![0.0, 1.0, 0.0];
    m.anchor_lo = vec![0.0, 0.25, 0.0];
    m.beta[0] = vec![10.0, 7.0, 3.0];
    m.reopen_slot(1);
    assert_eq!(m.beta[0], [10.0 - 2.0 * 1.25, 0.0, 3.0]);
}

/// A variance past the doubles is no scale: the slot is read at 1, not at an
/// infinite one.
#[test]
fn a_variance_past_the_doubles_is_read_at_a_scale_of_1() {
    let n = 9;
    let mut m = Kalman::new(cfg(n, 1, vec![100.0])).unwrap();
    let mut s = 23u64;
    for t in 0..6 {
        let x: Vec<f64> = (0..n)
            .map(|i| {
                let v = lcg(&mut s);
                if i == 0 { v.signum() * 1e200 } else { v }
            })
            .collect();
        m.stats.update(
            &std::iter::once(1.0).chain(x).collect::<Vec<_>>(),
            if t == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    assert_eq!(m.stats.parts().2[1], f64::INFINITY);
    m.anchor_scale = vec![2.0; n + 1];
    let (mut a, mut c) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    m.map_into_values(&mut a, &mut c);
    assert_eq!(a[1], 0.5);
    assert!(a[2..].iter().all(|a| a.is_finite() && *a > 0.0));
}
