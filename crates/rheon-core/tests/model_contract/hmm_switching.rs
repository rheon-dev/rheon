// `hmm` with a target: a Markov-switching regression (PLAN 806).

/// A switching regression on the contract's two features with an intercept
/// and `order` lags of the target, at given parameters where `given`, else
/// fitted from its first rows.
fn hmm_switching_cfg(order: usize, given: bool) -> HmmCfg {
    let m = 1 + K + order;
    let coefs = given.then(|| {
        let mut c = vec![0.0; 2 * m];
        c[0] = -1.0;
        c[1] = 1.0;
        c[m] = 1.0;
        c[m + 2] = -0.5;
        c
    });
    HmmCfg {
        means: None,
        covs: None,
        extras: Some(Box::new(HmmCfgExtras {
            switching: Some(Box::new(SwitchingCfg {
                intercept: true,
                order,
                switching: vec![true; m],
                switching_variance: true,
                variances: coefs.as_ref().map(|_| vec![0.5, 1.0]),
                coefs,
            })),
            ..Default::default()
        })),
        ..hmm_cfg()
    }
}

#[test]
fn hmm_switching() {
    // One target, the same `2K + 2` slots and the regime-weighted mean, and
    // `n_eff` on the shared recursion: the regimes' weights sum to the row's.
    let m = Hmm::new(hmm_switching_cfg(0, true)).unwrap();
    assert_eq!(m.n_targets(), 1, "the regressed target");
    assert_eq!(m.n_features(), K);
    assert_eq!(m.n_outputs(), 7, "p_0, p_1, p1_0, p1_1, state, loglik, pred");
    let r = probe_with(m, 1, Some(&Hmm::n_eff));
    assert_eq!(r.kind, "hmm");
    assert_eq!(r.pred_len, r.n_outputs);
    assert_eq!(r.n_eff[0], 0.0);
    assert_eq!(r.n_eff[1], 1.0);
    assert!((r.n_eff[2] - (0.5f64.powf(1.0 / HALFLIFE) + 1.0)).abs() < 1e-12);
    assert!((r.after_gap - (r.before_gap * 0.5f64.powi(10) + 1.0)).abs() < 1e-9);
    assert!(r.roundtrips);
}
