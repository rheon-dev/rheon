// ---------------------------------------------------------------------------
// A window without a half-life forgets a wild value's rounding (task 981).
// ---------------------------------------------------------------------------

/// The window, the stream's rows, one a clock unit, and the wild one.
const WR_WINDOW: f64 = 40.0;
const WR_ROWS: usize = 500;
const WR_WILD: usize = 200;

/// Where a wild value stands.
#[derive(Clone, Copy, Debug, PartialEq)]
enum WrAt {
    Nowhere,
    Feature,
    Target,
}

/// Features and targets of spread about 1, one value of `size` among them.
fn wr_stream(targets: usize, label: bool, at: WrAt, size: f64) -> Vec<KishRow> {
    let mut s = 981u64;
    (0..WR_ROWS)
        .map(|i| {
            let mut x: Vec<f64> = (0..K).map(|_| lcg(&mut s)).collect();
            let noise = [lcg(&mut s), lcg(&mut s)];
            let mut y: Vec<Option<f64>> = (0..targets)
                .map(|j| Some(x[0] - 0.5 * x[j % K] + 3.0 + 0.2 * noise[j]))
                .collect();
            if label {
                y = vec![Some(((x[0] + noise[0]) * 1.5 + 1.5).floor().clamp(0.0, 2.0))];
            }
            if i == WR_WILD && at == WrAt::Feature {
                x[0] = size;
            }
            if i == WR_WILD && at == WrAt::Target {
                y[0] = Some(size);
            }
            (x, y, if i == 0 { 0.0 } else { 1.0 }, 1.0)
        })
        .collect()
}

/// Each row's weight and predictions.
type WrRead = Vec<(f64, Vec<f64>)>;

/// What [`wr_models`] hands each model to: its name, a run of it over a
/// stream, its targets, and whether its target is a label.
type WrEach<'a> = dyn FnMut(&str, &dyn Fn(&[KishRow]) -> WrRead, usize, bool) + 'a;

/// Each row's weight and predictions as the step reports them, a read
/// without the step being the same to the bit on every row.
fn wr_run<M: OnlineModel>(mut m: M, rows: &[KishRow]) -> WrRead {
    let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
    let mut step = Step::default();
    rows.iter()
        .enumerate()
        .map(|(i, (x, y, d, w))| {
            let read = m.predict(x, *d);
            m.step_into(x, y, *d, *w, &mut step);
            assert_eq!(bits(&read.pred), bits(&step.pred), "row {i}");
            (step.n_eff, step.pred.clone())
        })
        .collect()
}

/// The seven models that subtract a snapshot of their sums, but `marginal`,
/// each under a window without decay.
fn wr_models(run: &mut WrEach<'_>) {
    let window = Some(WR_WINDOW);
    let decay = kw_flat;
    let min_weight = 10.0;
    let ridge = |gaps| {
        let ridge = vec![1e-9];
        let cfg = EwRidgeCfg { decay: decay(), window, min_weight, ridge, ..ewridge_cfg() };
        EwRidge::new(EwRidgeCfg { target_gaps: gaps, ..cfg }).unwrap()
    };
    run("ewridge", &|r| wr_run(ridge(TargetGaps::OwnRows), r), 2, false);
    run("ewridge, pairwise", &|r| wr_run(ridge(TargetGaps::Pairwise), r), 2, false);
    let lasso = |select_half_life| {
        let cfg = LassoCfg { decay: decay(), window, min_weight, ..lasso_cfg() };
        Lasso::new(LassoCfg { select_half_life, ..cfg }).unwrap()
    };
    run("lasso", &|r| wr_run(lasso(None), r), 1, false);
    run("lasso, selecting faster", &|r| wr_run(lasso(Some(25.0)), r), 1, false);
    let cov = || {
        let stats = vec![EwCovStat::Mean, EwCovStat::Var, EwCovStat::Corr];
        let cfg = EwCovCfg { decay: decay(), window, min_weight, ..ew_cov_model_cfg() };
        EwCovModel::new(EwCovCfg { stats, lags: Vec::new(), ..cfg }).unwrap()
    };
    run("ew_cov", &|r| wr_run(cov(), r), 0, false);
    let class = |covariance| {
        let cfg = EwClassCfg { decay: decay(), window, min_weight, ..ew_class_cfg() };
        EwClass::new(EwClassCfg { covariance, ..cfg }).unwrap()
    };
    run("ew_class", &|r| wr_run(class(Covariance::Full), r), 1, true);
    run("ew_class, diagonal", &|r| wr_run(class(Covariance::Diagonal), r), 1, true);
    let ar = || {
        let cfg = ArCfg { decay: decay(), window, min_weight, ..ar_cfg() };
        Ar::new(cfg).unwrap()
    };
    run("ar", &|r| wr_run(ar(), r), 2, false);
    let vector_ar = || {
        let cfg = VectorArCfg { decay: decay(), window, min_weight, ..vector_ar_cfg() };
        VectorAr::new(cfg).unwrap()
    };
    run("vector_ar", &|r| wr_run(vector_ar(), r), 2, false);
}

/// Three windows after a wild value every model reads what it reads on the
/// stream without one, whatever its size: one to leave, one for the rows
/// rounded beside it, within which a window may yet start over, and one to
/// fill it. The sums kept its rounding for
/// good: at 1e8 beside a spread of 1 every later row was null or some 20
/// spreads off, and at 1e7 some hundredths of a spread.
#[test]
fn a_wild_value_is_forgotten_three_windows_on() {
    wr_models(&mut |name, run, targets, label| {
        let clean = run(&wr_stream(targets, label, WrAt::Nowhere, 0.0));
        for at in [WrAt::Feature, WrAt::Target] {
            if at == WrAt::Target && (targets == 0 || label) {
                continue;
            }
            for size in [1e5, 1e6, 1e7, 1e8, -1e9, 1e12, 1e30] {
                let wild = run(&wr_stream(targets, label, at, size));
                // The last lag of the wild row is three rows on.
                for i in WR_WILD + 4 + 3 * WR_WINDOW as usize..WR_ROWS {
                    let what = format!("{name}, {at:?} {size:e}, row {i}");
                    assert_eq!(wild[i].0, clean[i].0, "{what}");
                    for (got, want) in wild[i].1.iter().zip(&clean[i].1) {
                        assert_eq!(got.is_nan(), want.is_nan(), "{what}: {got} {want}");
                        let off = (got - want).abs() / want.abs().max(1.0);
                        assert!(want.is_nan() || off < 1e-7, "{what}: {got} {want}");
                    }
                }
            }
        }
    });
}

/// What the window holds after the value has left is counted: at a size its
/// rows keep digits beside, all of them; at one they keep none, the rows
/// learned since it left.
#[test]
fn a_window_reports_the_rows_it_is_read_from() {
    let left = WR_WILD + WR_WINDOW as usize;
    wr_models(&mut |name, run, targets, label| {
        let clean = run(&wr_stream(targets, label, WrAt::Nowhere, 0.0));
        let kept = run(&wr_stream(targets, label, WrAt::Feature, 1e6));
        let lost = run(&wr_stream(targets, label, WrAt::Feature, 1e9));
        let weight = |r: &[(f64, Vec<f64>)]| r.iter().map(|v| v.0).collect::<Vec<_>>();
        let (clean, kept, lost) = (weight(&clean), weight(&kept), weight(&lost));
        assert_eq!(clean, kept, "{name}");
        assert_eq!(clean[..left], lost[..left], "{name}");
        // The row it leaves on, or for a lagged model the row its last lag
        // does, is the first the window starts over from.
        let from = (left..left + 5).find(|&i| lost[i] < clean[i]);
        let from = from.unwrap_or_else(|| panic!("{name}: {:?}", &lost[left..left + 8]));
        assert!(lost[from] <= 1.0, "{name}: {}", lost[from]);
        for i in from + 1..from + 39 {
            assert_eq!(lost[i], (lost[i - 1] + 1.0).min(clean[i]), "{name}, row {i}");
        }
    });
}

/// Rows of weight 0 change nothing about it (hard rule 9): not the ones
/// between the value's leaving and the next learned row either.
#[test]
fn rows_of_no_weight_leave_the_rebuild_where_it_was() {
    let left = WR_WILD + WR_WINDOW as usize;
    wr_models(&mut |name, run, targets, label| {
        for size in [1e6, 1e9] {
            let rows = wr_stream(targets, label, WrAt::Feature, size);
            let without = run(&rows);
            let (mut with, mut kept) = (Vec::new(), Vec::new());
            for (i, row) in rows.iter().enumerate() {
                if i % 17 == 5 || i == left || i == left + 1 {
                    // On the row's own stamp, so that what it reads there is
                    // what the row reads.
                    with.push((vec![7.0; K], row.1.clone(), row.2, 0.0));
                    kept.push(false);
                    with.push((row.0.clone(), row.1.clone(), 0.0, row.3));
                } else {
                    with.push(row.clone());
                }
                kept.push(true);
            }
            let with = run(&with);
            let with: Vec<_> = with.iter().zip(&kept).filter(|(_, k)| **k).collect();
            for (i, ((got, _), want)) in with.iter().zip(&without).enumerate() {
                let what = format!("{name}, {size:e}, row {i}");
                assert_eq!(got.0, want.0, "{what}");
                let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got.1), bits(&want.1), "{what}");
            }
        }
    });
}

/// A target that holds a value for longer than the window, as a count that
/// is mostly 0 does, loses no rows: nothing says its spread is lost.
#[test]
fn a_target_that_goes_quiet_keeps_its_window() {
    wr_models(&mut |name, run, targets, label| {
        if targets == 0 || label {
            return;
        }
        let mut rows = wr_stream(targets, label, WrAt::Nowhere, 0.0);
        let clean = run(&rows);
        for (i, row) in rows.iter_mut().enumerate() {
            if (100..180).contains(&i) || (220..300).contains(&i) {
                row.1[0] = Some(4.0);
            }
        }
        let quiet = run(&rows);
        for i in 0..WR_ROWS {
            assert_eq!(quiet[i].0, clean[i].0, "{name}, row {i}");
        }
        for i in 350..WR_ROWS {
            for (got, want) in quiet[i].1.iter().zip(&clean[i].1) {
                assert!((got - want).abs() < 1e-7, "{name}, row {i}: {got} {want}");
            }
        }
    });
}
