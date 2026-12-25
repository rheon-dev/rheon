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
