use super::*;

fn model(cfg: OrdinalCfg) -> Ordinal {
    Ordinal::new(cfg).unwrap()
}

/// A row is its features and, where the model takes one, the offset after
/// them; the offset is 0 where it takes none or the row carries none.
#[test]
fn a_row_splits_into_features_and_offset() {
    let with = OrdinalCfg {
        n_features: 2,
        offset: true,
        ..OrdinalCfg::default()
    };
    let without = OrdinalCfg {
        offset: false,
        ..with.clone()
    };
    let x = [1.0, 2.0, 3.0];
    assert_eq!(split(&with, &x), (&x[..2], 3.0));
    assert_eq!(split(&without, &x), (&x[..2], 0.0));
    assert_eq!(split(&with, &x[..2]), (&x[..2], 0.0));
    assert_eq!(split(&with, &x[..1]), (&x[..1], 0.0));
}

/// The prior's weight is `R m`; the ridge's diagonal is it times each
/// feature's spread, floored at `1e-6 (s + μ²)`, and at 1 for a feature of
/// no value yet.
#[test]
fn the_ridge_is_the_priors_weight_times_each_spread() {
    let cfg = OrdinalCfg {
        ridge: 2.0,
        ..OrdinalCfg::default()
    };
    assert_eq!(Ordinal::prior_rows(&cfg, 3.0), 6.0);
    let mean = [1.0, 1e6, 0.0];
    let spread = [4.0, 1e-20, 0.0];
    let mut out = vec![9.0];
    Ordinal::ridge_into(&cfg, 3.0, &mean, &spread, &mut out);
    let floor = 1e-6 * (1e-20 + 1e12);
    assert_eq!(out, [24.0, 6.0 * floor, 6.0]);
}

/// Each class's pseudo-rows top its weight up to `s R m / C`.
#[test]
fn the_top_up_floors_each_class_at_its_share_of_the_priors_weight() {
    let cfg = OrdinalCfg {
        ridge: 6.0,
        ..OrdinalCfg::default()
    };
    let mut out = vec![9.0];
    Ordinal::kappa_into(&cfg, 1.0, &[0.0, 0.25, 5.0], 0.5, &mut out);
    assert_eq!(out, [1.0, 0.75, 0.0]);
    Ordinal::kappa_into(&cfg, 2.0, &[0.0, 0.25, 5.0], 1.0, &mut out);
    assert_eq!(out, [4.0, 3.75, 0.0]);
}

/// The weights' own size is 1 until it is kept otherwise.
#[test]
fn the_own_size_is_one_until_kept() {
    let mut m = model(OrdinalCfg::default());
    assert_eq!(m.unit(), 1.0);
    m.own_size = vec![2.5];
    assert_eq!(m.unit(), 2.5);
}

/// The moments are the learned rows' weighted means and spreads about them,
/// the offset's mean with them.
#[test]
fn the_moments_are_the_weighted_means_and_spreads() {
    let mut m = model(OrdinalCfg {
        n_features: 2,
        offset: true,
        ..OrdinalCfg::default()
    });
    let rows = [
        ([1.0, -2.0], 0.5, 2.0),
        ([3.0, 1.0], -1.0, 1.0),
        ([-1.0, 4.0], 2.0, 3.0),
        ([0.5, 0.25], 0.0, 0.5),
    ];
    let mut held = 0.0;
    for &(x, o, w) in &rows {
        m.learn_moments(&x, o, held, w);
        held += w;
    }
    let total = held;
    let mean =
        |f: &dyn Fn(usize) -> f64| (0..rows.len()).map(|i| rows[i].2 * f(i)).sum::<f64>() / total;
    for k in 0..2 {
        let mu = mean(&|i| rows[i].0[k]);
        let s = mean(&|i| (rows[i].0[k] - mu).powi(2));
        assert!((m.mean[k] - mu).abs() < 1e-14, "mean {k}");
        assert!((m.spread[k] - s).abs() < 1e-13, "spread {k}");
    }
    assert!((m.mean[2] - mean(&|i| rows[i].1)).abs() < 1e-14);
    let mut plain = model(OrdinalCfg {
        n_features: 2,
        ..OrdinalCfg::default()
    });
    plain.learn_moments(&[1.0, 1.0], 5.0, 0.0, 1.0);
    assert_eq!(plain.mean, [1.0, 1.0, 0.0]);
}

/// The buffered rows' `[x, class, weight, decay at arrival]` with the
/// arrivals given, one feature.
fn buffered(arrivals: &[f64], decay: f64) -> Ordinal {
    let mut m = model(OrdinalCfg::default());
    m.start.rows = arrivals.iter().flat_map(|&a| [1.0, 0.0, 2.0, a]).collect();
    m.start.decay = decay;
    m.start.decay_tried = 0.5;
    m.start.decay_mid = 0.25;
    m.start.learned = 3;
    m.start.at_room = true;
    m.w_label = 6.0;
    m.class_w = vec![6.0, 0.0, 0.0];
    m
}

/// The buffer's decay product is rescaled once it falls below `1e-150`,
/// every row's with it, and each row too old for the rescaled product is
/// forgotten.
#[test]
fn the_decay_product_is_held_clear_of_the_underflow() {
    let mut m = buffered(&[1.0, 1e-20], 1e-150);
    m.renormalize();
    assert_eq!(m.start.decay, 1e-150);
    assert_eq!(m.start.rows[3], 1.0);

    let mut m = buffered(&[1.0, 1e-100], 1e-200);
    m.renormalize();
    assert_eq!(m.start.decay, 1.0);
    assert_eq!(
        (m.start.rows[3], m.start.rows[7]),
        (1.0 / 1e-200, 1e-100 / 1e-200)
    );
    assert_eq!(
        (m.start.decay_tried, m.start.decay_mid),
        (0.5 / 1e-200, 0.25 / 1e-200)
    );
    assert_eq!(m.start.learned, 3);

    // Past `1e300` of the rescaled product: the oldest row goes, and a try's
    // products past the doubles read the largest.
    let mut m = buffered(&[1.0, 1e-20], 1e-310);
    m.renormalize();
    assert_eq!(m.start.rows.len(), 4);
    assert_eq!(m.start.rows[3], 1e-20 / 1e-310);
    assert_eq!(
        (m.start.decay_tried, m.start.decay_mid),
        (f64::MAX, f64::MAX)
    );

    // Every row gone: the fit starts again, its room's latch kept.
    let mut m = buffered(&[1.0], 1e-320);
    m.renormalize();
    assert!(m.start.rows.is_empty());
    assert_eq!((m.w_label, m.start.learned), (0.0, 0));
    assert_eq!(m.class_w, [0.0, 0.0, 0.0]);
    assert!(m.start.at_room);
}

/// The first try's start: slopes 0 and the thresholds at the classes'
/// cumulative shares, each class floored at the prior's pseudo-rows.
#[test]
fn the_cold_start_puts_the_thresholds_at_the_cumulative_shares() {
    let mut m = model(OrdinalCfg {
        n_features: 2,
        offset: true,
        ridge: 3.0,
        ..OrdinalCfg::default()
    });
    // `[x1, x2, offset, class, weight, decay]`, classes 0, 2, 2.
    m.start.rows = vec![0.0; 18];
    m.start.rows[9] = 2.0;
    m.start.rows[15] = 2.0;
    m.mean[2] = 0.5;
    let v = [4.0, 1.0, 3.0];
    let got = m.cold_start(&v, 1.0);
    // Class weights 4, 0, 4, floored at `3 · 1 / 3 = 1`: shares 4, 1, 4 of 9.
    let logit = |p: f64| (p / (1.0 - p)).ln();
    let t1 = logit(4.0 / 9.0) + 0.5;
    let t2 = logit(5.0 / 9.0) + 0.5;
    assert!((got[0] - t1).abs() < 1e-15, "{got:?}");
    assert!((got[1] - (t2 - t1).ln()).abs() < 1e-14, "{got:?}");
    assert_eq!(got[2..], [0.0, 0.0]);
}

/// A fit with a class at every weight of the guard: a row is served only
/// where the learned weights, their squared-decay sum and their squares are
/// all above 0.
#[test]
fn a_read_without_weights_is_withheld_by_the_gate() {
    let mut m = model(OrdinalCfg::default());
    for i in 0..120 {
        let x = [((i * 7) % 11) as f64 / 5.0 - 1.0];
        m.step(&x, &[Some((i % 3) as f64)], 1.0, 1.0);
    }
    let passes = |f: &dyn Fn(&mut Ordinal)| {
        let mut m = m.clone();
        f(&mut m);
        let mut pred = Vec::new();
        m.read(&[0.1], 0.0, &mut pred, &mut Work::default())
    };
    assert!(passes(&|_| {}));
    assert!(!passes(&|m| m.class_w.fill(0.0)));
    assert!(!passes(&|m| m.w_d2 = 0.0));
    assert!(!passes(&|m| m.class_w2 = 0.0));
    // Even under a limit past the doubles' end, where an infinite variance
    // would be within it: the weights of no size are refused first.
    assert!(!passes(&|m| {
        m.cfg.max_se = 1e200;
        m.w_d2 = 0.0;
    }));
}

/// A row exactly `1e300` of the rescaled product's new rows is kept: only one
/// past it is forgotten.
#[test]
fn a_row_at_the_rescaled_products_end_is_kept() {
    let now = 2f64.powi(-1000);
    let old = 1e300 * now;
    let mut m = buffered(&[old, old * 0.5], now);
    m.renormalize();
    assert_eq!(m.start.rows.len(), 8);
    assert_eq!(m.start.rows[3], 1e300);
}

/// The plateau reads the decay since the last try, `decay / decay_tried`,
/// and since the row midway to the next, `decay / decay_mid`.
#[test]
fn the_plateau_reads_the_decay_since_the_last_try_and_its_midway() {
    let at = |tried: f64, mid: f64| {
        let mut m = model(OrdinalCfg::default());
        m.start.decay = 0.04;
        m.start.decay_tried = tried;
        m.start.decay_mid = mid;
        m.plateaued()
    };
    // 0.04 of a row midway kept 0.4: past `0.04^0.65 = 0.12`.
    assert!(at(1.0, 0.1));
    // Only 0.4 kept since the last try: not a plateau.
    assert!(!at(0.1, 0.1));
    // The midway row kept no more than the try: not one either.
    assert!(!at(1.0, 1.0));
}
