// ---------------------------------------------------------------------------
// Every kind that keeps rows, or snapshots, and learns a row late, saved
// after every row.
// ---------------------------------------------------------------------------
//
// Under `label_clock` a row can be learned after younger rows, and a window
// of the clock puts it in its place among them. What that leaves is a state
// like any other: saved after any row, late or not, it loads, saves back the
// same bytes, and goes on to the bit beside the model that was not saved.
// Left out are the kinds that refuse `label_clock` with a window: `realized`,
// `power_variation`, `hawkes`, `spectral`, `ar`, `vector_ar` and `audit`, and
// `corrchange`'s monitor and sequential tests.

/// A stamped row: its place on the clock, the step from the newest row
/// counted before it, its weight at that row, and for a late row the decay
/// it has taken and the clock units that is over.
struct LateStamped {
    x: Vec<f64>,
    y: Vec<Option<f64>>,
    at: f64,
    d: f64,
    w: f64,
    late: Option<(f64, f64)>,
}

/// 70 rows, a third of them at up to `LATE_REACH` before the newest and some of
/// those tied with a row held; one in ten of weight 0, a target now and
/// then absent, and two gaps of `gap`.
fn late_stamped(features: usize, targets: usize, decay: Decay, gap: f64) -> Vec<LateStamped> {
    let mut s = 968_u64;
    let mut unit = move || 0.5 * (lcg(&mut s) + 1.0);
    let mut newest = 0.0_f64;
    (0..70)
        .map(|i| {
            let x: Vec<f64> = (0..features).map(|_| 2.0 * unit() - 1.0).collect();
            let e = 0.2 * unit();
            let y = (0..targets)
                .map(|j| {
                    let v = 0.5 * (j as f64 + 1.0) + x.first().copied().unwrap_or(0.0) + e;
                    (i % 9 != 4 + j).then_some(v)
                })
                .collect();
            let own = if i % 10 == 6 { 0.0 } else { 0.5 + unit() };
            let back = 0.75 * (unit() * LATE_REACH / 0.75).floor();
            if i > 3 && unit() < 1.0 / 3.0 && back > 0.0 {
                let age = decay.factor(back);
                let (at, w, late) = (newest - back, own * age, Some((age, back)));
                return LateStamped { x, y, at, d: 0.0, w, late };
            }
            let d = match i {
                0 => 0.0,
                30 | 55 => gap,
                _ => 0.75,
            };
            let at = newest + d;
            // A row of weight 0 moves no clock: the next row's step is from
            // the row before it.
            if own > 0.0 {
                newest = at;
            }
            LateStamped { x, y, at, d: if own > 0.0 { d } else { 0.0 }, w: own, late: None }
        })
        .collect()
}

/// One kind's stream, saved after every row, every copy going on beside it.
/// The first failure's message, or how many late rows were learned.
fn late_states_inner<M: OnlineModel>(name: &str, make: &dyn Fn() -> M, decay: Decay, gap: f64) {
    let mut m = make();
    let rows = late_stamped(m.n_features(), m.n_targets(), decay, gap);
    assert!(rows.iter().filter(|r| r.late.is_some() && r.w > 0.0).count() > 10);
    let bytes = |m: &M| rmp_serde::to_vec_named(&m.state()).unwrap();
    let go = |m: &mut M, r: &LateStamped| {
        m.stamp_next(Stamp::Raw(r.at, 0.0));
        if let Some((age, clock)) = r.late {
            m.hold_row_age(age, clock);
        }
        m.step(&r.x, &r.y, r.d, r.w)
    };
    let mut copies: Vec<M> = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        let s = go(&mut m, r);
        let now = bytes(&m);
        for (c, copy) in copies.iter_mut().enumerate() {
            let t = go(copy, r);
            same_step(&format!("{name}, saved after row {c}"), i, &s, &t);
            assert!(bytes(copy) == now, "{name}, saved after row {c}: other bytes at row {i}");
        }
        let state = rheon_testkit::decode_state(&now).unwrap();
        let copy = M::restore(&state)
            .unwrap_or_else(|e| panic!("{name}: the state after row {i} is refused: {e}"));
        assert!(bytes(&copy) == now, "{name}: the state after row {i} saves back other bytes");
        copies.push(copy);
    }
}

/// [`late_states_inner`], a failure returned under the kind's name so that
/// one kind's does not hide another's.
fn late_states<M: OnlineModel>(
    failed: &mut Vec<String>,
    name: &str,
    make: impl Fn() -> M,
    decay: Decay,
    gap: f64,
) {
    let run = std::panic::AssertUnwindSafe(|| late_states_inner(name, &make, decay, gap));
    if std::panic::catch_unwind(run).is_err() {
        failed.push(name.to_string());
    }
}

/// The span of the windows set here; the configurations that bring their own
/// have one of at least 7.
const LATE_SPAN: f64 = 12.5;
const LATE_REACH: f64 = 7.0;
/// A gap longer than the windows.
const LATE_GAP: f64 = 21.0;

#[test]
fn a_state_saved_after_a_late_row_goes_on_in_every_window_that_keeps_rows() {
    let inf = Decay::Halflife(f64::INFINITY);
    let (span, f) = (Some(LATE_SPAN), &mut Vec::new());
    let r = LATE_GAP;
    late_states(f, "ewm_moments", || EwmMoments::new(stamped_window(ewm_moments_cfg(), |c| {
        c.decay = inf;
        c.clocked = true;
        c.window_clock = span;
    })).unwrap(), inf, r);
    late_states(f, "isotonic", || Isotonic::new(stamped_window(isotonic_cfg(), |c| {
        c.decay = inf;
        c.window_clock = span;
    })).unwrap(), inf, r);
    late_states(f, "ddsketch", || {
        DdSketchModel::new(stamped_window(ddsketch_cfg(), |c| c.window_clock = span)).unwrap()
    }, ddsketch_cfg().decay, r);
    late_states(f, "expectile", || Expectile::new(expectile_clock_cfg()).unwrap(), expectile_clock_cfg().decay, r);
    late_states(f, "dependence", || Dependence::new(dependence_clock_cfg()).unwrap(), inf, r);
    late_states(f, "krls", || Krls::new(krls_window_clock_cfg()).unwrap(), krls_window_clock_cfg().decay, r);
    late_states(f, "knn_regressor", || KnnRegressor::new(knn_regressor_rbf_clock()).unwrap(), inf, r);
    late_states(f, "knn_classifier", || KnnClassifier::new(knn_classifier_clock()).unwrap(), inf, r);
    // A critical value given, and one drawn: the drawn form's gaps are short
    // of its windows, so each of its draws yields a value.
    for (form, crit, gap) in [("given", Some(1.0), r), ("drawn", None, 1.5)] {
        late_states(f, &format!("corrchange, {form}"), || CorrChange::new(stamped_window(corrchange_cfg(), |c| {
            c.kind = CorrChangeKind::Window;
            c.span_rows = 0;
            c.span_clock = span;
            c.crit = crit;
            c.permute_every_rows = usize::MAX;
            c.permute_every = crit.is_none().then_some(5.0);
        })).unwrap(), corrchange_cfg().decay, gap);
    }
    assert!(f.is_empty(), "a state after a late row does not go on: {f:?}");
}

#[test]
fn a_state_saved_after_a_late_row_goes_on_in_every_window_that_keeps_snapshots() {
    let (span, f) = (Some(LATE_SPAN), &mut Vec::new());
    let r = LATE_GAP;
    for (form, decay) in [("no decay", Decay::Halflife(f64::INFINITY)), ("a half-life", decay())] {
        late_states(f, &format!("ewridge, {form}"), || {
            EwRidge::new(stamped_window(ewridge_cfg(), |c| { c.decay = decay; c.window = span; })).unwrap()
        }, decay, r);
        late_states(f, &format!("lasso, {form}"), || {
            Lasso::new(stamped_window(lasso_cfg(), |c| { c.decay = decay; c.window = span; })).unwrap()
        }, decay, r);
        late_states(f, &format!("ew_cov, {form}"), || {
            EwCovModel::new(stamped_window(ew_cov_model_cfg(), |c| {
                c.decay = decay;
                c.lags = Vec::new();
                c.stats.retain(|t| *t != EwCovStat::LagCorr);
                c.window = span;
            })).unwrap()
        }, decay, r);
        late_states(f, &format!("ew_class, {form}"), || {
            EwClass::new(stamped_window(ew_class_cfg(), |c| { c.decay = decay; c.window = span; })).unwrap()
        }, decay, r);
        late_states(f, &format!("marginal, {form}"), || {
            Marginal::new(stamped_window(marginal_cfg(), |c| { c.decay = decay; c.window = span; })).unwrap()
        }, decay, r);
    }
    assert!(f.is_empty(), "a state after a late row does not go on: {f:?}");
}
