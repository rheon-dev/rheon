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

/// `(Σw)² / Σw²` and `Σw` of the rows of age under the window at row `i`,
/// from integer weights and clocks that are whole quarters: exact but for the
/// one division.
fn ss_oracle(at: &[f64], w: &[u64], i: usize) -> (f64, f64) {
    let inside = (0..i).filter(|&j| at[i] - at[j] < SS_WINDOW);
    let (s, q) = inside.fold((0, 0), |(s, q), j| (s + w[j], q + w[j] * w[j]));
    (if q == 0 { 0.0 } else { (s * s) as f64 / q as f64 }, s as f64)
}

/// Step a model through [`ss_steps`], handing it no stamp, so that the step
/// brings the window to the row: its answer is that of a twin handed each
/// row's stamp, which brings it there before the step reads anything.
/// Where `own` says every row counts whole toward every target, the sizes are
/// held to the oracle too, and the null predictions to the floor: on Kish's
/// size where the model reads that, else on the weight.
fn ss_check<M: OnlineModel>(
    build: impl Fn() -> M,
    targets: usize,
    y_of: fn(&[f64], usize) -> f64,
    own: bool,
) {
    let (mut m, mut twin) = (build(), build());
    m.set_min_weight_kish(true); // the floor taken as the default one
    twin.set_min_weight_kish(true);
    let kind = m.state().model.kind();
    let steps = ss_steps();
    let at: Vec<f64> = steps.iter().scan(0.0, |t, d| { *t += d; Some(*t) }).collect();
    let weights: Vec<u64> = (0..steps.len()).map(|i| 1 + (i % 3) as u64).collect();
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
        let (kish, weight) = ss_oracle(&at, &weights, i);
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
    let cfg = LassoCfg {
        decay: kw_flat(),
        window: Some(SS_WINDOW),
        min_weight: SS_FLOOR,
        ..lasso_cfg()
    };
    ss_check(|| Lasso::new(cfg.clone()).unwrap(), 1, kish_line, true);
}

#[test]
fn ewridge_answers_at_the_window_of_its_row() {
    for target_gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
        let cfg = EwRidgeCfg {
            decay: kw_flat(),
            window: Some(SS_WINDOW),
            min_weight: SS_FLOOR,
            target_gaps,
            ..ewridge_cfg()
        };
        ss_check(|| EwRidge::new(cfg.clone()).unwrap(), 2, kish_line, true);
    }
}

#[test]
fn ar_answers_at_the_window_of_its_row() {
    let cfg = ArCfg { window: Some(SS_WINDOW), ..ar_cfg() };
    ss_check(|| Ar::new(cfg.clone()).unwrap(), 2, kish_line, false);
}

#[test]
fn vector_ar_answers_at_the_window_of_its_row() {
    let cfg = VectorArCfg { window: Some(SS_WINDOW), ..vector_ar_cfg() };
    ss_check(|| VectorAr::new(cfg.clone()).unwrap(), 2, kish_line, false);
}

#[test]
fn spectral_answers_at_the_window_of_its_row() {
    let cfg = SpectralCfg { window: Some(SS_WINDOW), ..spectral_cfg() };
    let targets = cfg.n_targets;
    ss_check(|| Spectral::new(cfg.clone()).unwrap(), targets, kish_line, false);
}

/// `expectile` writes both sizes itself, from the rows it holds.
#[test]
fn expectile_answers_at_the_window_of_its_row() {
    let cfg = ExpectileCfg {
        decay: kw_flat(),
        window_clock: Some(SS_WINDOW),
        min_weight: SS_FLOOR,
        refit_rows: 0,
        ..expectile_cfg()
    };
    ss_check(|| Expectile::new(cfg.clone()).unwrap(), 2, kish_line, true);
}

/// `krls` and `isotonic` hold their rows and read them at the row's place.
#[test]
fn krls_and_isotonic_answer_at_the_window_of_their_row() {
    let cfg = KrlsCfg { window_clock: Some(SS_WINDOW), ..krls_window_clock_cfg() };
    ss_check(|| Krls::new(cfg.clone()).unwrap(), 2, kish_line, false);
    let cfg = IsotonicCfg {
        decay: kw_flat(),
        window_clock: Some(SS_WINDOW),
        min_weight: SS_FLOOR,
        ..isotonic_cfg()
    };
    ss_check(|| Isotonic::new(cfg.clone()).unwrap(), 2, kish_line, true);
}

#[test]
fn ew_cov_answers_at_the_window_of_its_row() {
    let cfg = EwCovCfg {
        decay: kw_flat(),
        window: Some(SS_WINDOW),
        min_weight: SS_FLOOR,
        stats: vec![EwCovStat::Mean, EwCovStat::Var, EwCovStat::Corr],
        lags: Vec::new(),
        ..ew_cov_model_cfg()
    };
    ss_check(|| EwCovModel::new(cfg.clone()).unwrap(), 0, kish_line, true);
}

#[test]
fn ew_class_answers_at_the_window_of_its_row() {
    let cfg = EwClassCfg {
        decay: kw_flat(),
        window: Some(SS_WINDOW),
        min_weight: SS_FLOOR,
        ..ew_class_cfg()
    };
    ss_check(|| EwClass::new(cfg.clone()).unwrap(), 1, kish_label, true);
}

#[test]
fn marginal_answers_at_the_window_of_its_row() {
    let cfg = MarginalCfg {
        decay: kw_flat(),
        window: Some(SS_WINDOW),
        min_weight: vec![SS_FLOOR; 2],
        lags: Vec::new(),
        ..marginal_cfg()
    };
    ss_check(|| Marginal::new(cfg.clone()).unwrap(), 2, kish_line, true);
}
