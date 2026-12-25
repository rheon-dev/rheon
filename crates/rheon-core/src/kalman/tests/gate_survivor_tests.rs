//! What `cargo mutants` found untested in `kalman/gate.rs`.

use super::gate::raw_posterior_information;
use super::*;

/// Where each target has a covariance of its own, its gate reads the
/// coefficients its own rows have determined: a target seen on two rows in
/// three after the slopes are sized reads `e` from the posterior those rows
/// give, by faer's LU, and not from the other target's.
#[test]
fn each_targets_gate_reads_its_own_covariance() {
    let nf = 3;
    let mut c = cfg(nf, 2, vec![f64::INFINITY]);
    c.noise_units = true;
    c.calibrated_noise = true;
    c.min_weight = 0.0;
    let mut m = Kalman::new(c).unwrap();
    m.set_inflation_limit(1.0);
    m.set_inflation_form(crate::InflationForm::Bound);
    let mut s = 43u64;
    let (mut seen, mut sized_at) = (Vec::new(), None);
    let mut anchor = (Vec::new(), Vec::new());
    for i in 0..30usize {
        let x: Vec<f64> = (0..nf).map(|_| normal(&mut s)).collect();
        let y = x.iter().sum::<f64>() + normal(&mut s);
        let (mean, lo, _) = m.stats.parts();
        let before = (
            (1..=nf).map(|j| mean[j] + lo[j]).collect::<Vec<_>>(),
            (1..=nf).map(|j| m.current_scale(j).0).collect::<Vec<_>>(),
        );
        let second = sized_at.is_none() || i % 3 != 0;
        let ys = [Some(y), second.then_some(y)];
        m.step(&x, &ys, if i == 0 { 0.0 } else { 1.0 }, 1.0);
        if second {
            seen.push((x, y));
        }
        if sized_at.is_none() && (1..=nf).all(|j| m.sized::<false>(1, j)) {
            sized_at = Some(i);
            anchor = before;
        }
        let Some(t0) = sized_at else { continue };
        let a = raw_posterior_information(&seen, t0, 1.0, &anchor.0, &anchor.1);
        let inv = crate::oracle::inverse(&a);
        let n = seen.len() as f64;
        let k = nf + 1;
        let e: f64 = 1.0
            + (1..k)
                .map(|j| {
                    let sc = m.current_scale(j).0;
                    (n * sc * sc * inv[j * k + j]).min(1.0)
                })
                .sum::<f64>();
        let mut got = Vec::new();
        assert!(m.bound_gate_into(&mut got));
        let want = crate::bound_ratio(e, n);
        assert!(
            (got[1] - want).abs() <= 1e-9 * want || got[1] == want,
            "row {i}: {} against {want}",
            got[1]
        );
    }
    assert!(seen.len() < 25 && sized_at.is_some());
}

/// Over a given noise `r` the covariance is absolute and a slope's share is
/// `s₁ P_ii / r`: against faer's LU on the information summed in units of
/// `r`, where the intercept's prior, sized to `p0 r` at the start, is
/// `1 / p0`.
#[test]
fn a_given_noise_divides_the_credit() {
    let nf = 3;
    for p0 in [0.1, 0.01] {
        let mut c = cfg(nf, 1, vec![f64::INFINITY]);
        c.obs_var = Some(4.0);
        c.calibrated_noise = true;
        c.min_weight = 0.0;
        c.p0 = p0;
        let mut m = Kalman::new(c).unwrap();
        m.set_inflation_limit(1.0);
        m.set_inflation_form(crate::InflationForm::Bound);
        let mut s = 41u64;
        let (mut rows, mut sized_at) = (Vec::new(), None);
        let mut anchor = (Vec::new(), Vec::new());
        for i in 0..30usize {
            let x: Vec<f64> = (0..nf).map(|_| normal(&mut s)).collect();
            let y = x.iter().sum::<f64>() + normal(&mut s);
            let (mean, lo, _) = m.stats.parts();
            let before = (
                (1..=nf).map(|j| mean[j] + lo[j]).collect::<Vec<_>>(),
                (1..=nf).map(|j| m.current_scale(j).0).collect::<Vec<_>>(),
            );
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            rows.push((x, y));
            if sized_at.is_none() && (1..=nf).all(|j| m.sized::<false>(0, j)) {
                sized_at = Some(i);
                anchor = before;
            }
            let Some(t0) = sized_at else { continue };
            let mut a = raw_posterior_information(&rows, t0, p0, &anchor.0, &anchor.1);
            let k = nf + 1;
            let one: Vec<f64> = std::iter::once(1.0)
                .chain(anchor.0.iter().copied())
                .collect();
            for r in 0..k {
                for col in 0..k {
                    a[r * k + col] += one[r] * one[col] / p0;
                }
            }
            let inv = crate::oracle::inverse(&a);
            let n = (i + 1) as f64;
            let want: f64 = 1.0
                + (1..k)
                    .map(|j| {
                        let sc = m.current_scale(j).0;
                        (n * sc * sc * inv[j * k + j]).min(1.0)
                    })
                    .sum::<f64>();
            let got = m.gate_count(0);
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "p0 {p0}, row {i}: {got} against {want}"
            );
        }
        assert!(m.gate_count(0) < 4.0);
    }
}

/// Where the noise is not calibrated the mean weight reads 1, so `N = Σ
/// min(1, w)` and `M = Σ min(w, 1)`: at weights of 1 and more, the rows.
/// With `e = k` there, a first row of weight 100 and rows of weight 1 after
/// it open on row `2 k + 2`.
#[test]
fn an_uncalibrated_gate_reads_its_weights_against_one() {
    let nf = 3;
    let mut c = cfg(nf, 1, vec![f64::INFINITY]);
    c.calibrated_noise = true;
    c.min_weight = 0.0;
    let mut m = Kalman::new(c).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let e = (nf + 1) as f64;
    let mut s = 47u64;
    for i in 1..=12usize {
        let x: Vec<f64> = (0..nf).map(|_| normal(&mut s)).collect();
        let y = x.iter().sum::<f64>() + normal(&mut s);
        let w = if i == 1 { 100.0 } else { 1.0 };
        m.step(&x, &[Some(y)], if i == 1 { 0.0 } else { 1.0 }, w);
        let mut got = Vec::new();
        assert!(m.bound_gate_into(&mut got));
        let want = if i < 2 * (nf + 1) + 2 {
            crate::bound_ratio(e, i as f64)
        } else {
            1.0
        };
        assert_eq!(got, [want], "row {i}");
    }
}

/// The bound is a linear-Gaussian filter's: asked for the per-row form
/// again, or on another observation model, the gate reads each row's own
/// variance.
#[test]
fn only_a_gaussian_filter_asked_for_it_reads_the_bound() {
    let counts = KalmanObs {
        family: KalmanFamily::Poisson,
        link: KalmanLink::Log,
        filter: KalmanFilter::Ekf,
        ..Default::default()
    };
    let mut got = Vec::new();
    for (obs, takes) in [(KalmanObs::default(), true), (counts, false)] {
        let mut c = cfg(2, 1, vec![f64::INFINITY]);
        c.obs = obs;
        // A nonlinear family's noise on the states is given, not matched to
        // a coefficient half-life.
        (c.half_life, c.q) = (Vec::new(), Some(vec![1e-4; 3]));
        let mut m = Kalman::new(c).unwrap();
        assert!(!m.bound_gate_into(&mut got), "before it is asked");
        m.set_inflation_form(crate::InflationForm::Bound);
        assert_eq!(m.bound_gate_into(&mut got), takes);
        m.set_inflation_form(crate::InflationForm::InSample);
        assert!(!m.bound_gate_into(&mut got), "asked for the per-row form");
    }
}
