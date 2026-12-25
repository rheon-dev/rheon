//! Each feature's scale over every row its target learned on, up to its last
//! row inside the band: the standard deviation with an intercept, the root mean
//! square through the origin, held lazily and written whole into a saved state.

use super::*;
use crate::OnlineModel;

#[test]
fn a_saved_state_carries_the_scales_of_its_rows() {
    for intercept in [true, false] {
        let mut cfg = super::refit_tests::adaptive(RobustLoss::Quantile { tau: 0.5 })
            .cfg()
            .clone();
        cfg.decay = Decay::Lam(1.0);
        cfg.n_features = 2;
        cfg.standardize = true;
        cfg.fit_intercept = intercept;
        cfg.refit_rows = 0;
        cfg.min_weight = 0.0;
        // Solves a few rows apart, so a band row's scales wait unread.
        cfg.solve_every = 7.0;
        let mut m = Robust::new(cfg).unwrap();
        let mut xs: Vec<[f64; 2]> = Vec::new();
        let (mut deferred, mut outside) = (0, 0);
        let mut held = [0.0_f64; 2];
        for i in 0..80_u32 {
            let t = f64::from(i);
            // A level, so that the root mean square is far from the deviation.
            let x = [3.0 + (t * 0.37).sin(), -5.0 + 2.0 * (t * 0.91).cos()];
            let band = m.wband[0];
            m.step(&x, &[Some(x[0] - x[1] + (t * 2.3).sin())], 1.0, 1.0);
            xs.push(x);
            deferred += usize::from(m.spread_scale_dirty.first() == Some(&true));
            let back = Robust::restore(&m.state()).unwrap();
            let n = xs.len() as f64;
            // A row outside the band leaves the scales as its predecessor
            // had them; a row inside it brings them up to every row so far.
            let inside = m.wband[0] > band;
            outside += usize::from(!inside);
            for c in 0..2 {
                let mean = xs.iter().map(|x| x[c]).sum::<f64>() / n;
                let about = if intercept { mean } else { 0.0 };
                let want = (xs.iter().map(|x| (x[c] - about).powi(2)).sum::<f64>() / n).sqrt();
                if inside {
                    held[c] = want;
                }
                let want = held[c];
                let got = back.spread_scale[0][c];
                assert!(
                    (got - want).abs() < 1e-9 * want.max(1.0),
                    "intercept {intercept} row {i} column {c}: {got} for {want}"
                );
            }
        }
        assert!(deferred > 0, "no row deferred its scales");
        assert!(outside > 0, "every row was inside the band");
    }
}
