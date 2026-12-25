/// Scratch (review of 1019): between equal columns the split is the prior's.
#[test]
#[ignore = "scratch"]
fn review_the_split_between_equal_columns_is_the_priors() {
    for (sum, intercept, standardize) in [
        (false, false, false),
        (false, false, true),
        (false, true, false),
        (false, true, true),
        (true, false, false),
        (true, true, false),
    ] {
        for (what, ridge, tau, c0) in [
            ("prior_from 1e-12", 0.0, Some(1e-12), false),
            ("prior_from 1e-9", 0.0, Some(1e-9), false),
            ("coef_prior ridge 1e-12", 1e-12, None, true),
            ("coef_prior ridge 1e-9", 1e-9, None, true),
            ("both", 1e-12, Some(1e-12), true),
        ] {
            let k = 2 + usize::from(intercept);
            let mut to = vec![0.0; k - 2];
            to.extend([0.1, 0.3]);
            let mut m = model((sum, intercept, standardize), ridge, tau, None);
            if c0 {
                let mut cfg = (*m.cfg).clone();
                cfg.coef_prior = Some(vec![to.clone()]);
                m = match EwRidge::new(cfg) {
                    Ok(m) => m,
                    Err(e) => {
                        println!("{what} sum {sum} icpt {intercept} std {standardize}: refused: {e}");
                        continue;
                    }
                };
            }
            let mut r = Draw(0x9E37_79B9_7F4A_7C15);
            for i in 0..60 {
                let a = r.unit() - 0.5;
                if tau.is_some() {
                    m.set_dynamic_prior(Some(vec![to.clone()])).unwrap();
                }
                let y = 0.7 * a + 0.1 * (r.unit() - 0.5);
                m.step(&[a, a], &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            if tau.is_some() {
                m.set_dynamic_prior(Some(vec![to.clone()])).unwrap();
            }
            let from = |start: Option<[f64; 2]>| {
                let mut m = m.clone();
                m.beta = start.map(|s| {
                    let mut b = vec![0.0; k - 2];
                    b.extend(s);
                    crate::model::Fit(vec![b])
                });
                m.solve();
                let b = &m.coefficients().unwrap()[0];
                [b[k - 2], b[k - 1]]
            };
            let cold = from(None);
            let warm = from(Some([0.4, -0.1]));
            println!(
                "{what:>24} sum {sum:>5} icpt {intercept:>5} std {standardize:>5}: cold {cold:?} split {:+.6} (prior -0.2), warm-cold {:.1e}",
                cold[0] - cold[1],
                (warm[0] - cold[0]).abs().max((warm[1] - cold[1]).abs())
            );
        }
    }
}
