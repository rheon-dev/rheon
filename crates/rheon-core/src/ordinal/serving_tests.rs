use super::*;

/// One feature, three classes, the label following the feature's sign with a
/// share of other classes.
fn row(i: usize) -> ([f64; 1], f64) {
    let x = ((i * 7) % 11) as f64 / 5.0 - 1.0;
    let y = match (i % 5, x > 0.0) {
        (0, _) => 1,
        (1, true) => 0,
        (1, false) => 2,
        (_, true) => 2,
        (_, false) => 0,
    };
    ([x], f64::from(y))
}

fn served(m: &Ordinal, floor: f64) -> (bool, Vec<f64>) {
    let mut pred = Vec::new();
    let passed = m.read(&[0.4], floor, &mut pred, &mut Work::default());
    (passed, pred)
}

/// Nothing is read before the start installs a fit, nor under a floor the
/// learned weight does not meet: a NaN prediction, and not the gate's doing.
/// After both, the class probabilities are read.
#[test]
fn a_read_waits_for_the_start_and_the_floor() {
    let mut m = Ordinal::new(OrdinalCfg {
        max_se: f64::INFINITY,
        ..OrdinalCfg::default()
    })
    .unwrap();
    let mut i = 0;
    while !m.start.installed {
        let (passed, pred) = served(&m, 0.0);
        assert!(
            passed && pred.iter().all(|p| p.is_nan()),
            "row {i}: {pred:?}"
        );
        assert_eq!(pred.len(), 4);
        // Nothing is identified until the start installs a fit.
        assert_eq!(m.own_reason(), Reason::NotIdentified);
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
        i += 1;
        assert!(i < 500, "the start never installed");
    }
    assert_eq!(m.own_reason(), Reason::None);
    let (passed, pred) = served(&m, i as f64);
    assert!(passed && pred.iter().all(|p| !p.is_nan()), "{pred:?}");
    assert!((pred[1] + pred[2] + pred[3] - 1.0).abs() < 1e-12);
    let (passed, pred) = served(&m, i as f64 + 0.5);
    assert!(passed && pred.iter().all(|p| p.is_nan()), "{pred:?}");
}

/// Under the logit the shares' variance is the row's own, so the shares are
/// not read: at a tiny ridge a class never taken leaves the cumulative share
/// below it at 1 in the doubles, where the link's factor is 0/0, and the row
/// is served all the same.
#[test]
fn a_share_rounded_to_one_does_not_reach_the_logits_gate() {
    let mut m = Ordinal::new(OrdinalCfg {
        ridge: 1e-14,
        ..OrdinalCfg::default()
    })
    .unwrap();
    for i in 0..400 {
        let x = [((i * 7) % 11) as f64 / 5.0 - 1.0];
        let y = f64::from((i % 3 == 0) != (x[0] > 0.0));
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    // The third class is never taken.
    let mut shares = Vec::new();
    shares_into(
        &m.class_w,
        Ordinal::prior_rows(&m.cfg, m.unit()) / 3.0,
        &mut shares,
    );
    assert_eq!(shares[0] + shares[1], 1.0);
    let (passed, pred) = served(&m, 0.0);
    assert!(passed && pred.iter().all(|p| !p.is_nan()), "{pred:?}");
}
