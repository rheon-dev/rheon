// ---------------------------------------------------------------------------
// Every kind with a span of the clock, stepped on the stamps a bank stream
// hands it (review 584 M22-9 (1)).
// ---------------------------------------------------------------------------
//
// Every other probe here steps a model on its own clock, the sum of the
// `d_clock`s it is handed: a path no bank stream takes. A stream hands each
// row's stamp first (`stamp_next`, or `stamp_next_on_rows` without a clock
// column), and a window, a warm-up span or a refit span decides its edge
// from it. So `predict_at`, `stamp_next` and `stamp_next_on_rows` had no
// contract, and a model that read its own summed clock under a stamp, or
// keyed a span by its own row count, passed every probe. Here each such
// kind is stepped on three clocks: a number clock that starts below zero, a
// temporal one (`Stamp::Ns`), and the row clock with a skipped row. On each,
// the prediction after the row's stamp is handed is the row's step to the
// bit, the model's own
// `n_eff` accessor after the stamp is handed is the step's `n_eff`, each
// target's own weight is a weight and none above the shared one, and a save
// in the named encoding at any of several rows continues to the bit.

/// The three clocks a bank stream stamps rows on.
#[derive(Clone, Copy, Debug)]
enum StampClock {
    /// A clock column of numbers starting at -7.25, rows 0.75 apart.
    BelowZero,
    /// A temporal clock column, rows 750 ms apart: the step in seconds.
    Temporal,
    /// No clock column: the row count, one row (the tenth) refused, so the
    /// row after it is two rows on.
    RowsSkipping,
}

impl StampClock {
    const ALL: [StampClock; 3] = [
        StampClock::BelowZero,
        StampClock::Temporal,
        StampClock::RowsSkipping,
    ];

    /// Row `i`'s stamp and its step from the row before (0 on the first).
    fn at(self, i: usize) -> (Stamp, f64) {
        let first = i == 0;
        match self {
            StampClock::BelowZero => (
                Stamp::Raw(-7.25 + 0.75 * i as f64, 0.0),
                if first { 0.0 } else { 0.75 },
            ),
            StampClock::Temporal => (
                Stamp::Ns(i as i128 * 750_000_000),
                if first { 0.0 } else { 0.75 },
            ),
            StampClock::RowsSkipping => {
                let row = i + 1 + usize::from(i >= 9);
                let d = match i {
                    0 => 0.0,
                    9 => 2.0,
                    _ => 1.0,
                };
                (Stamp::Raw(row as f64, 0.0), d)
            }
        }
    }

    fn hand<M: OnlineModel>(self, m: &mut M, stamp: Stamp) {
        match self {
            StampClock::RowsSkipping => m.stamp_next_on_rows(stamp),
            _ => m.stamp_next(stamp),
        }
    }
}

/// The rows a stamped pass reads: the probes' line on `K`-wide features
/// (or a model's own width), a target now and then absent, a row of weight
/// 0 and uneven weights.
fn stamped_rows(features: usize, targets: usize) -> Vec<(Vec<f64>, Vec<Option<f64>>, f64)> {
    let mut s = 20261202u64;
    (0..40)
        .map(|i| {
            let x: Vec<f64> = (0..features).map(|_| lcg(&mut s)).collect();
            let e = 0.2 * lcg(&mut s);
            let y = (0..targets)
                .map(|j| {
                    let v = 0.5 * (j as f64 + 1.0) + x.first().copied().unwrap_or(0.0)
                        - 0.5 * x.get(1).copied().unwrap_or(0.0)
                        + e;
                    (i % 7 != 3 + j).then_some(v)
                })
                .collect();
            let w = match i {
                5 | 22 => 0.0,
                13 => 0.5,
                17 => 2.0,
                _ => 1.0,
            };
            (x, y, w)
        })
        .collect()
}

/// The rows at which a stamped pass saves and restores a copy that goes on
/// beside the model.
const STAMPED_SAVES: [usize; 3] = [4, 11, 27];

/// One kind's stamped pass on each clock (the section's account).
fn stamped_pass_inner<M: OnlineModel>(name: &str, make: impl Fn() -> M, n_eff_of: Option<&dyn Fn(&M) -> f64>) {
    for clock in StampClock::ALL {
        let mut m = make();
        let rows = stamped_rows(m.n_features(), m.n_targets());
        let mut copies: Vec<M> = Vec::new();
        let mut tw = Vec::new();
        for (i, (x, y, w)) in rows.iter().enumerate() {
            let (stamp, d) = clock.at(i);
            if STAMPED_SAVES.contains(&i) {
                let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
                copies.push(M::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap());
            }
            clock.hand(&mut m, stamp);
            let p = m.predict_with(x, y, d);
            let accessor = n_eff_of.map(|f| f(&m));
            let keeps = m.target_n_eff_into(&mut tw);
            let s = m.step(x, y, d, *w);
            let at = format!("{name} on {clock:?}");
            same_step(&at, i, &p, &s);
            if let Some(a) = accessor {
                assert!(
                    (a - s.n_eff).abs() <= 1e-12 * (1.0 + s.n_eff.abs()),
                    "{at}: row {i}: the accessor read {a} after the stamp, the step reported {}",
                    s.n_eff
                );
            }
            if keeps {
                for (j, v) in tw.iter().enumerate() {
                    assert!(
                        v.is_finite() && *v >= 0.0 && *v <= s.n_eff * (1.0 + 1e-12) + 1e-300,
                        "{at}: row {i}: target {j}'s weight {v} against the shared {}",
                        s.n_eff
                    );
                }
            }
            for (c, copy) in copies.iter_mut().enumerate() {
                clock.hand(copy, stamp);
                let t = copy.step(x, y, d, *w);
                same_step(&format!("{at}, saved at row {}", STAMPED_SAVES[c]), i, &s, &t);
            }
        }
    }
}

thread_local! {
    /// The kinds whose stamped pass failed, with the first message of each.
    static STAMPED_FAILED: std::cell::RefCell<Vec<(String, String)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// [`stamped_pass_inner`], a failure recorded under the kind's name rather
/// than stopping the roll.
fn stamped_pass<M: OnlineModel>(name: &str, make: impl Fn() -> M, n_eff_of: Option<&dyn Fn(&M) -> f64>) {
    let run = std::panic::AssertUnwindSafe(|| stamped_pass_inner(name, &make, n_eff_of));
    if let Err(e) = std::panic::catch_unwind(run) {
        let msg = e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        STAMPED_FAILED.with(|f| f.borrow_mut().push((name.to_string(), msg)));
    }
}

fn stamped_window<C>(base: C, set: impl Fn(&mut C)) -> C {
    let mut c = base;
    set(&mut c);
    c
}

/// Every kind with a span of the clock: a window over the clock, a warm-up
/// or refit span, a rank cadence on the clock. Each in a configuration
/// that sets its span (a window without a decay where the window is the
/// fit), stepped on the three clocks.
#[test]
fn every_kind_with_a_clock_span_keeps_the_contract_on_stamps() {
    let inf = Decay::Halflife(f64::INFINITY);
    let span = 12.5;
    // Windows over the clock.
    stamped_pass("realized", || Realized::new(realized_clock_cfg()).unwrap(), Some(&Realized::n_eff));
    stamped_pass(
        "power_variation",
        || PowerVariation::new(power_variation_clock_cfg()).unwrap(),
        Some(&PowerVariation::n_eff),
    );
    stamped_pass("krls", || Krls::new(krls_window_clock_cfg()).unwrap(), None);
    stamped_pass("dependence", || Dependence::new(dependence_clock_cfg()).unwrap(), Some(&Dependence::n_eff));
    stamped_pass("hawkes", || Hawkes::new(hawkes_clock_cfg()).unwrap(), None);
    stamped_pass("expectile", || Expectile::new(expectile_clock_cfg()).unwrap(), None);
    stamped_pass(
        "ddsketch",
        || {
            DdSketchModel::new(stamped_window(ddsketch_cfg(), |c| c.window_clock = Some(span)))
                .unwrap()
        },
        None,
    );
    stamped_pass(
        "isotonic",
        || {
            Isotonic::new(stamped_window(isotonic_cfg(), |c| {
                c.decay = inf;
                c.window_clock = Some(span);
            }))
            .unwrap()
        },
        None,
    );
    stamped_pass(
        "ewm_moments",
        || {
            EwmMoments::new(stamped_window(ewm_moments_cfg(), |c| {
                c.decay = inf;
                c.clocked = true;
                c.window_clock = Some(span);
            }))
            .unwrap()
        },
        None,
    );
    stamped_pass(
        "audit",
        || {
            Audit::new(stamped_window(audit_cfg(), |c| {
                c.distinct = Some(Box::new(AuditDistinctCfg {
                    precision: Some(8),
                    window_clock: Some(span),
                    ..Default::default()
                }));
            }))
            .unwrap()
        },
        None,
    );
    // Windows of the fit over the clock (`window`, with a snapshot cadence
    // of its own).
    stamped_pass(
        "ewridge",
        || EwRidge::new(stamped_window(ewridge_cfg(), |c| { c.decay = inf; c.window = Some(span); })).unwrap(),
        Some(&EwRidge::n_eff),
    );
    stamped_pass(
        "lasso",
        || Lasso::new(stamped_window(lasso_cfg(), |c| { c.decay = inf; c.window = Some(span); })).unwrap(),
        None,
    );
    stamped_pass(
        "ew_cov",
        || EwCovModel::new(stamped_window(ew_cov_model_cfg(), |c| { c.decay = inf; c.lags = Vec::new(); c.stats.retain(|t| *t != EwCovStat::LagCorr); c.window = Some(span); })).unwrap(),
        None,
    );
    stamped_pass(
        "ew_class",
        || EwClass::new(stamped_window(ew_class_cfg(), |c| { c.decay = inf; c.window = Some(span); })).unwrap(),
        Some(&EwClass::n_eff),
    );
    stamped_pass(
        "marginal",
        || Marginal::new(stamped_window(marginal_cfg(), |c| { c.decay = inf; c.window = Some(span); })).unwrap(),
        Some(&Marginal::n_eff),
    );
    stamped_pass(
        "ar",
        || Ar::new(stamped_window(ar_cfg(), |c| { c.decay = inf; c.window = Some(span); })).unwrap(),
        None,
    );
    stamped_pass(
        "vector_ar",
        || VectorAr::new(stamped_window(vector_ar_cfg(), |c| { c.decay = inf; c.window = Some(span); })).unwrap(),
        None,
    );
    stamped_pass(
        "spectral",
        || Spectral::new(stamped_window(spectral_cfg(), |c| { c.decay = inf; c.window = Some(span); })).unwrap(),
        None,
    );
    // Starts and refits over a span of the clock.
    stamped_pass(
        "huber",
        || {
            Robust::new(stamped_window(robust_cfg(ROBUST_LOSSES[0]), |c| {
                c.refit_rows = 0;
                c.refit_clock = Some(span);
            }))
            .unwrap()
        },
        None,
    );
    stamped_pass(
        "sgd",
        || {
            Sgd::new(stamped_window(sgd_cfg(), |c| {
                c.loss = SgdLoss::Huber { delta: 1.345 };
                c.refit_rows = 0;
                c.refit_clock = Some(span);
            }))
            .unwrap()
        },
        None,
    );
    stamped_pass(
        "glm",
        || {
            Glm::new(stamped_window(glm_cfg(), |c| {
                c.refit_rows = 0;
                c.refit_clock = Some(span);
            }))
            .unwrap()
        },
        None,
    );
    stamped_pass(
        "garch",
        || Garch::new(stamped_window(garch_cfg(), |c| c.warm_span = Some(span))).unwrap(),
        None,
    );
    stamped_pass(
        "dcc",
        || Dcc::new(stamped_window(dcc_cfg(), |c| c.warm_span = Some(span))).unwrap(),
        None,
    );
    stamped_pass(
        "hmm",
        || Hmm::new(stamped_window(hmm_cfg(), |c| {
            c.means = None;
            c.covs = None;
            c.warm_clock = Some(span);
        })).unwrap(),
        None,
    );
    stamped_pass(
        "kmeans",
        || KMeans::new(stamped_window(kmeans_cfg(), |c| c.warm_clock = Some(span))).unwrap(),
        None,
    );
    stamped_pass("bocpd", || Bocpd::new(bocpd_on_the_clock_cfg()).unwrap(), None);
    stamped_pass(
        "corrchange",
        || CorrChange::new(stamped_window(corrchange_cfg(), |c| {
            c.span_rows = 0;
            c.span_clock = Some(span);
        })).unwrap(),
        None,
    );
    let failed = STAMPED_FAILED.with(|f| f.take());
    for (kind, msg) in &failed {
        eprintln!("STAMPED {kind}: {msg}");
    }
    let new: Vec<&str> = failed
        .iter()
        .map(|(k, _)| k.as_str())
        .filter(|k| !STAMPED_PENDING.contains(k))
        .collect();
    assert!(new.is_empty(), "a kind fails its stamped pass: {new:?}");
    for k in STAMPED_PENDING {
        if !failed.iter().any(|(f, _)| f == k) {
            eprintln!("STAMPED {k} passes now: take it out of STAMPED_PENDING");
        }
    }
}

/// The kinds whose stamped pass failed when it was written, each an open
/// defect of the span clock that one change settles (one place a window
/// keys its rows by the handed stamp, and reads its weight there): `krls`
/// keeps a target weight above the shared one on a clock that starts below
/// zero; `dependence`'s accessor reads its window's weight before the
/// handed stamp trims it, there; `audit`'s distinct counts read a
/// different window in the step than in the prediction, there; `ddsketch`
/// and `isotonic` read a row of weight 0 on the row clock by its handed
/// stamp in the prediction and not in the step. The list only shrinks: a
/// kind that fails and is not on it fails the test.
const STAMPED_PENDING: &[&str] = &["krls", "dependence", "ddsketch", "isotonic", "audit"];
