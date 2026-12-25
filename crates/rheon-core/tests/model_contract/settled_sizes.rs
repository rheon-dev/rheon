// ---------------------------------------------------------------------------
// The sizes a windowed model's step gates on and reports are those of the
// rows inside the window at the row predicted, where the step itself brings
// the window there.
// ---------------------------------------------------------------------------

/// The window, in clock units, and the floor.
const SS_WINDOW: f64 = 10.0;
const SS_FLOOR: f64 = 5.0;

/// 30 rows a unit apart, then one 9.5 later, which finds one of them inside;
/// a run that fills the window again; one past every row; and a run more.
fn ss_steps() -> Vec<f64> {
    let mut d = vec![1.0; 30];
    d[0] = 0.0;
    d.push(9.5);
    d.extend([1.0; 12]);
    d.push(25.0);
    d.extend([0.5; 12]);
    d.push(6.25);
    d.extend([1.0; 3]);
    d
}

/// A stream's weights, which end of the window is closed, and the half-life.
struct SsForm {
    weight_of: fn(usize) -> u64,
    closed: WindowClosed,
    half_life: f64,
}

/// Weights of 1 to 3 without a decay; a window closed at both ends, which a
/// row exactly its length old is inside of; every fourth row of weight 0; and
/// a decay, with all of these.
fn ss_forms() -> [SsForm; 4] {
    let (plain, zeros): (fn(usize) -> u64, fn(usize) -> u64) = (
        |i| 1 + (i % 3) as u64,
        |i| if i % 4 == 2 { 0 } else { 1 + (i % 3) as u64 },
    );
    let (right, both, flat) = (WindowClosed::Right, WindowClosed::Both, f64::INFINITY);
    [
        SsForm { weight_of: plain, closed: right, half_life: flat },
        SsForm { weight_of: plain, closed: both, half_life: flat },
        SsForm { weight_of: zeros, closed: right, half_life: flat },
        SsForm { weight_of: zeros, closed: both, half_life: 7.0 },
    ]
}

/// `(Σw)² / Σw²` and `Σw` of the rows inside the window at row `i`, each
/// weight decayed to the row before `i`: a model ages at every step, and it is
/// the bank that hands a row of weight 0 no time. Without a decay the sums are
/// of whole numbers and exact.
fn ss_oracle(at: &[f64], w: &[u64], i: usize, form: &SsForm) -> (f64, f64) {
    let inside = |j: &usize| match form.closed {
        WindowClosed::Right => at[i] - at[*j] < SS_WINDOW,
        WindowClosed::Both => at[i] - at[*j] <= SS_WINDOW,
    };
    let last = at[i.saturating_sub(1)];
    let (s, q) = (0..i).filter(inside).fold((0.0, 0.0), |(s, q), j| {
        let u = w[j] as f64 * 0.5_f64.powf((last - at[j]) / form.half_life);
        (s + u, q + u * u)
    });
    (if q == 0.0 { 0.0 } else { s * s / q }, s)
}

/// Step a model through [`ss_steps`], handing it no stamp, so that the step
/// brings the window to the row: its answer is that of a twin handed each
/// row's stamp, which brings it there before the step reads anything.
/// Where `own` says every row counts whole toward every target, the sizes are
/// held to the oracle too, and the null predictions to the floor: on Kish's
/// size where the model reads that, else on the weight. `build` takes the
/// decay and, for a model whose settings hold it, the closed end; every one of
/// [`ss_forms`] is run.
fn ss_check<M: OnlineModel>(
    build: impl Fn(Decay, WindowClosed) -> M,
    targets: usize,
    y_of: fn(&[f64], usize) -> f64,
    own: bool,
) {
    for form in ss_forms() {
        ss_check_form(&build, targets, y_of, own, &form);
    }
}

/// [`ss_check`] for a model that takes no decay beside a window.
fn ss_check_flat<M: OnlineModel>(
    build: impl Fn(WindowClosed) -> M,
    targets: usize,
    y_of: fn(&[f64], usize) -> f64,
    own: bool,
) {
    for form in ss_forms() {
        let form = SsForm { half_life: f64::INFINITY, ..form };
        ss_check_form(&|_, closed| build(closed), targets, y_of, own, &form);
    }
}

fn ss_check_form<M: OnlineModel>(
    build: &impl Fn(Decay, WindowClosed) -> M,
    targets: usize,
    y_of: fn(&[f64], usize) -> f64,
    own: bool,
    form: &SsForm,
) {
    let decay = Decay::Halflife(form.half_life);
    let (mut m, mut twin) = (build(decay, form.closed), build(decay, form.closed));
    m.set_min_weight_kish(true); // the floor taken as the default one
    twin.set_min_weight_kish(true);
    m.set_window_closed(form.closed);
    twin.set_window_closed(form.closed);
    let kind = m.state().model.kind();
    let steps = ss_steps();
    let at: Vec<f64> = steps.iter().scan(0.0, |t, d| { *t += d; Some(*t) }).collect();
    let weights: Vec<u64> = (0..steps.len()).map(form.weight_of).collect();
    let mut s = 1075u64;
    let (mut step, mut told) = (Step::default(), Step::default());
    let (mut served, mut short) = (0, 0);
    for (i, (&d, &w)) in steps.iter().zip(&weights).enumerate() {
        let x: Vec<f64> = (0..m.n_features()).map(|_| lcg(&mut s)).collect();
        let y: Vec<Option<f64>> = (0..targets).map(|j| Some(y_of(&[lcg(&mut s), 0.3], j))).collect();
        m.step_into(&x, &y, d, w as f64, &mut step);
        twin.stamp_next(Stamp::Raw(at[i], 0.0));
        twin.step_into(&x, &y, d, w as f64, &mut told);
        // Two things `step_into` reads before the window is brought to the row
        // are left out, as no caller that hands a stamp meets them: a target's
        // own weight, which `predict_reported` reads at the same place, and
        // `vector_ar`'s reason, read before the solve the row brings due.
        step.target_n_eff.clone_from(&told.target_n_eff);
        if kind == "vector_ar" {
            step.withheld = told.withheld;
        }
        assert!(same_bits(&step, &told), "{kind}: row {i}: {step:?}, told its stamp {told:?}");
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&step.target_kish), bits(&told.target_kish), "{kind}: row {i}");
        if !own {
            continue;
        }
        let (kish, weight) = ss_oracle(&at, &weights, i, form);
        assert_eq!(step.target_kish.is_empty(), !m.min_weight_kish(), "{kind}: the floor's size");
        for got in &step.target_kish {
            assert!((got - kish).abs() <= 1e-12 * kish, "{kind}: row {i}: {got}, the rows' {kish}");
        }
        let got = step.n_eff;
        assert!((got - weight).abs() <= 1e-12 * weight, "{kind}: row {i}: {got}, the rows' {weight}");
        let size = if m.min_weight_kish() { kish } else { weight };
        if size < SS_FLOOR {
            assert!(step.pred.iter().all(|v| v.is_nan()), "{kind}: row {i}: served on {size}");
            short += 1;
        } else {
            served += usize::from(step.pred.iter().any(|v| !v.is_nan()));
        }
    }
    if own {
        assert!(short > 5, "{kind}: {short}");
        assert!(served > 20 || step.pred.is_empty(), "{kind}: {served}");
    }
}

#[test]
fn lasso_answers_at_the_window_of_its_row() {
    let cfg = |decay| LassoCfg {
        decay,
        window: Some(SS_WINDOW),
        min_weight: SS_FLOOR,
        ..lasso_cfg()
    };
    ss_check(|decay, _| Lasso::new(cfg(decay)).unwrap(), 1, kish_line, true);
}

#[test]
fn ewridge_answers_at_the_window_of_its_row() {
    for target_gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
        let cfg = |decay| EwRidgeCfg {
            decay,
            window: Some(SS_WINDOW),
            min_weight: SS_FLOOR,
            target_gaps,
            ..ewridge_cfg()
        };
        ss_check(|decay, _| EwRidge::new(cfg(decay)).unwrap(), 2, kish_line, true);
    }
}

#[test]
fn ar_answers_at_the_window_of_its_row() {
    let cfg = |decay| ArCfg { decay, window: Some(SS_WINDOW), ..ar_cfg() };
    ss_check(|decay, _| Ar::new(cfg(decay)).unwrap(), 2, kish_line, false);
}

#[test]
fn vector_ar_answers_at_the_window_of_its_row() {
    let cfg = |decay| VectorArCfg { decay, window: Some(SS_WINDOW), ..vector_ar_cfg() };
    ss_check(|decay, _| VectorAr::new(cfg(decay)).unwrap(), 2, kish_line, false);
}

#[test]
fn spectral_answers_at_the_window_of_its_row() {
    let cfg = |decay| SpectralCfg { decay, window: Some(SS_WINDOW), ..spectral_cfg() };
    let targets = spectral_cfg().n_targets;
    ss_check(|decay, _| Spectral::new(cfg(decay)).unwrap(), targets, kish_line, false);
}

/// `expectile` writes both sizes itself, from the rows it holds.
#[test]
fn expectile_answers_at_the_window_of_its_row() {
    let cfg = |closed| ExpectileCfg {
        decay: kw_flat(),
        closed,
        window_clock: Some(SS_WINDOW),
        min_weight: SS_FLOOR,
        refit_rows: 0,
        ..expectile_cfg()
    };
    ss_check_flat(|closed| Expectile::new(cfg(closed)).unwrap(), 2, kish_line, true);
}

/// `krls` and `isotonic` hold their rows and read them at the row's place.
#[test]
fn krls_and_isotonic_answer_at_the_window_of_their_row() {
    let cfg = |closed| KrlsCfg { closed, window_clock: Some(SS_WINDOW), ..krls_window_clock_cfg() };
    ss_check_flat(|closed| Krls::new(cfg(closed)).unwrap(), 2, kish_line, false);
    let cfg = |decay, closed| IsotonicCfg {
        decay,
        closed,
        window_clock: Some(SS_WINDOW),
        min_weight: SS_FLOOR,
        ..isotonic_cfg()
    };
    ss_check(|decay, closed| Isotonic::new(cfg(decay, closed)).unwrap(), 2, kish_line, true);
}

#[test]
fn ew_cov_answers_at_the_window_of_its_row() {
    let cfg = |decay| EwCovCfg {
        decay,
        window: Some(SS_WINDOW),
        min_weight: SS_FLOOR,
        stats: vec![EwCovStat::Mean, EwCovStat::Var, EwCovStat::Corr],
        lags: Vec::new(),
        ..ew_cov_model_cfg()
    };
    ss_check(|decay, _| EwCovModel::new(cfg(decay)).unwrap(), 0, kish_line, true);
}

#[test]
fn ew_class_answers_at_the_window_of_its_row() {
    let cfg = |decay| EwClassCfg {
        decay,
        window: Some(SS_WINDOW),
        min_weight: SS_FLOOR,
        ..ew_class_cfg()
    };
    ss_check(|decay, _| EwClass::new(cfg(decay)).unwrap(), 1, kish_label, true);
}

#[test]
fn marginal_answers_at_the_window_of_its_row() {
    let cfg = |decay| MarginalCfg {
        decay,
        window: Some(SS_WINDOW),
        min_weight: vec![SS_FLOOR; 2],
        lags: Vec::new(),
        ..marginal_cfg()
    };
    ss_check(|decay, _| Marginal::new(cfg(decay)).unwrap(), 2, kish_line, true);
}
