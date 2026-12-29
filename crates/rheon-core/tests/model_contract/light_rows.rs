// ---------------------------------------------------------------------------
// What a row teaches goes to nothing with its weight
// ---------------------------------------------------------------------------
//
// A row of weight `w` whose value lies `d` spreads out adds `w d²` to a
// decayed sum of squares, where an ordinary row adds about 1. One row of
// weight 1e-6, 1e-12 or 1e-100 is far out here at `w d² = 1/100`, and at most
// 1e6 spreads: a hundredth of an ordinary row's worth, so the fit after it is
// the one the same row leaves at the same weight and an ordinary value. What
// the row's place alone does is held apart, against its weight 0. A model that
// reads the row's value at a whole row's weight anywhere, in a test that
// starts its fit again as in a sum, fails here.

/// The rows of a light-row stream, and where its light row stands: past 25
/// half-lives, so that every start is over, with 5 half-lives after it.
const LIGHT_ROWS: usize = 600;
const LIGHT_AT: usize = 500;

/// Where the light row is far out.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Far {
    Feature,
    Target,
}

/// A stream of the kind's own sort: a line in two features with a product
/// of them and noise, its labels where `binary`, and for `garch` a
/// GARCH(1,1)'s returns.
fn light_stream(kind: &str, targets: usize, binary: bool) -> Vec<(Vec<f64>, Vec<Option<f64>>)> {
    let mut s = 20261229_u64;
    let mut returns = vec![(1.0f64, 0.0f64); targets];
    (0..LIGHT_ROWS)
        .map(|_| {
            let x: Vec<f64> = (0..K).map(|_| lcg(&mut s) * 3.0).collect();
            let y = (0..targets)
                .map(|j| {
                    if kind == "garch" {
                        let (v, e) = &mut returns[j];
                        *v = 0.20 + 0.30 * *e * *e + 0.50 * *v;
                        *e = v.sqrt() * (0..12).map(|_| 0.5 * lcg(&mut s)).sum::<f64>();
                        return Some(*e);
                    }
                    let y = 0.5 * (j as f64 + 1.0) + x[0] - 0.5 * x[1]
                        + 0.5 * x[0] * x[1]
                        + 1.5 * lcg(&mut s);
                    Some(if binary { f64::from(y > 0.5) } else { y })
                })
                .collect();
            (x, y)
        })
        .collect()
}

/// How a kind's later fit is read.
enum Read<'a, M> {
    /// Its outputs, each one's move over its own spread: a fit that is one
    /// answer.
    Outputs(&'a dyn Fn(&M, &Step) -> Vec<f64>),
    /// Its mean loss: labels, and draws a row takes whatever it weighs,
    /// differ between two fits that are as good.
    Loss(&'a dyn Fn(&Step, &[Option<f64>]) -> f64),
}

/// A light row, at `(weight, spreads out, where)`.
type Light = (f64, f64, Far);

/// What one kind's light rows move of the fit after them.
#[derive(Debug, Clone, Copy)]
struct Moved {
    kind: &'static str,
    /// The most a far value moves it, against the same row at an ordinary
    /// value and the same weight, and the row that does.
    far: (f64, Light),
    /// The most the row moves it at an ordinary value, against its weight 0:
    /// what its presence does.
    present: (f64, f64),
}

/// The fit read at each row after the `run` light ones.
fn light_fit<M: OnlineModel>(
    build: &dyn Fn() -> M,
    read: &Read<'_, M>,
    rows: &[(Vec<f64>, Vec<Option<f64>>)],
    (w, by, far): Light,
    run: usize,
) -> Vec<Vec<f64>> {
    let mut m = build();
    let mut out = Vec::new();
    for (i, (x, y)) in rows.iter().enumerate() {
        let (mut x, mut y, mut weight) = (x.clone(), y.clone(), 1.0);
        if (LIGHT_AT + 1 - run..=LIGHT_AT).contains(&i) {
            weight = w;
            match far {
                Far::Feature => x[0] += by,
                Far::Target => y.iter_mut().flatten().for_each(|y| *y += by),
            }
        }
        let step = m.step(&x, &y, if i == 0 { 0.0 } else { 1.0 }, weight);
        if i > LIGHT_AT {
            out.push(match read {
                Read::Outputs(f) => f(&m, &step),
                Read::Loss(f) => vec![f(&step, &y)],
            });
        }
    }
    out
}

/// How far apart two fits are: the worst output's root mean square distance
/// over its spread in `without`, or the mean losses' over the loss; infinite
/// where one of the two has no number and the other has.
fn light_apart<M>(read: &Read<'_, M>, with: &[Vec<f64>], without: &[Vec<f64>]) -> f64 {
    let slots = without[0].len();
    assert!(slots > 0, "no output to read");
    let mut worst = 0.0f64;
    let mut read_any = false;
    for slot in 0..slots {
        let mut pairs = Vec::new();
        for (a, b) in with.iter().zip(without) {
            match (a[slot].is_finite(), b[slot].is_finite()) {
                (true, true) => pairs.push((a[slot], b[slot])),
                (false, false) => {}
                _ => return f64::INFINITY,
            }
        }
        read_any |= !pairs.is_empty();
        let n = pairs.len() as f64;
        let mean = |f: &dyn Fn(&(f64, f64)) -> f64| pairs.iter().map(f).sum::<f64>() / n;
        let level = mean(&|p| p.1);
        let (moved, of) = match read {
            Read::Outputs(_) => (
                mean(&|p| (p.0 - p.1).powi(2)).sqrt(),
                mean(&|p| (p.1 - level).powi(2)).sqrt(),
            ),
            Read::Loss(_) => ((mean(&|p| p.0) - level).abs(), level.abs()),
        };
        if moved > 0.0 {
            worst = worst.max(moved / of);
        }
    }
    assert!(read_any, "no number to read");
    worst
}

/// One kind's [`Moved`] over the light rows. `order` is the highest moment it
/// reads, 2 for most: far out is `w d^order = 1/100`.
fn light<M: OnlineModel>(
    kind: &'static str,
    (targets, binary, order, run): (usize, bool, i32, usize),
    build: impl Fn() -> M,
    read: Read<'_, M>,
) -> Moved {
    let rows = light_stream(kind, targets, binary);
    let fit = |row: Light| light_fit(&build, &read, &rows, row, run);
    let mut all = Moved {
        kind,
        far: (-1.0, (0.0, 0.0, Far::Feature)),
        present: (-1.0, 0.0),
    };
    let without = fit((0.0, 0.0, Far::Feature));
    for w in [1e-6f64, 1e-12, 1e-100] {
        let plain = fit((w, 0.0, Far::Feature));
        let present = light_apart(&read, &plain, &without);
        if present > all.present.0 {
            all.present = (present, w);
        }
        for far in [Far::Feature, Far::Target] {
            // A label is a class, and no class is far out.
            if far == Far::Target && (targets == 0 || binary) {
                continue;
            }
            let by = (0.01 / w).powf(1.0 / f64::from(order)).min(1e6);
            for by in [by, -by] {
                let moved = light_apart(&read, &fit((w, by, far)), &plain);
                if moved > all.far.0 {
                    all.far = (moved, (w, by, far));
                }
            }
        }
    }
    all
}

/// The step's predictions.
fn pred<M>(_: &M, s: &Step) -> Vec<f64> {
    s.pred.clone()
}

/// The squared error, over every target.
fn squared(s: &Step, y: &[Option<f64>]) -> f64 {
    s.pred.iter().zip(y).map(|(p, y)| (p - y.unwrap()).powi(2)).sum()
}

/// The squared error of the second class's probability, after the label's
/// and the first class's slots.
fn brier(s: &Step, y: &[Option<f64>]) -> f64 {
    (s.pred[2] - y[0].unwrap()).powi(2)
}

macro_rules! light_cases {
    ($run:expr; $($kind:literal, $targets:expr, $binary:expr, $order:expr, $read:expr, $build:expr;)*) => {
        vec![$(light($kind, ($targets, $binary, $order, $run), || $build, $read)),*]
    };
}

/// The worst move of each kind of tree or rule, whose counts do not decay, by
/// `run` light rows one after another.
fn light_trees(run: usize) -> Vec<Moved> {
    light_cases! { run;
        "hoeffding_tree_classifier", 1, true, 2, Read::Outputs(&pred), HoeffdingTreeClassifier::new(hoeffding_tree_classifier_cfg()).unwrap();
        "hoeffding_tree_regressor", 2, false, 2, Read::Outputs(&pred), HoeffdingTreeRegressor::new(hoeffding_tree_regressor_cfg()).unwrap();
        "half_space_trees", 0, false, 2, Read::Loss(&|s, _| s.pred[0]), HalfSpaceTrees::new(half_space_trees_cfg()).unwrap();
        "amf_classifier", 1, true, 2, Read::Loss(&brier), AmfClassifier::new(amf_classifier_cfg()).unwrap();
        "amf_regressor", 2, false, 2, Read::Loss(&squared), AmfRegressor::new(amf_regressor_cfg()).unwrap();
        "hat_classifier", 1, true, 2, Read::Loss(&brier), HatClassifier::new(hat_classifier_cfg()).unwrap();
        "hat_regressor", 2, false, 2, Read::Loss(&squared), HatRegressor::new(hat_regressor_cfg()).unwrap();
        "sgt_classifier", 1, true, 2, Read::Outputs(&pred), SgtClassifier::new(sgt_classifier_cfg()).unwrap();
        "sgt_regressor", 2, false, 2, Read::Outputs(&pred), SgtRegressor::new(sgt_regressor_cfg()).unwrap();
        "amrules", 2, false, 2, Read::Loss(&squared), AmRules::new(amrules_cfg()).unwrap();
        "arf_classifier", 1, true, 2, Read::Loss(&brier), ArfClassifier::new(arf_classifier_cfg()).unwrap();
        "arf_regressor", 2, false, 2, Read::Loss(&squared), ArfRegressor::new(arf_regressor_cfg()).unwrap();
        "online_bagging_classifier", 1, true, 2, Read::Loss(&brier), online_bagging_classifier_model();
        "online_bagging_regressor", 2, false, 2, Read::Loss(&squared), online_bagging_regressor_model();
        "online_boosting_classifier", 1, true, 2, Read::Loss(&brier), online_boosting_classifier_model();
    }
}

/// Every kind's worst move by one light row.
fn light_all() -> Vec<Moved> {
    let mut all = light_cases! { 1;
        "ewridge", 2, false, 2, Read::Outputs(&pred), EwRidge::new(ewridge_cfg()).unwrap();
        "rls", 2, false, 2, Read::Outputs(&pred), Rls::new(rls_cfg()).unwrap();
        "lasso", 1, false, 2, Read::Outputs(&pred), Lasso::new(lasso_cfg()).unwrap();
        "kalman", 2, false, 2, Read::Outputs(&pred), Kalman::new(kalman_cfg()).unwrap();
        "robust", 2, false, 2, Read::Outputs(&pred), Robust::new(robust_cfg(ROBUST_LOSSES[0])).unwrap();
        "robust", 2, false, 2, Read::Outputs(&pred), Robust::new(robust_cfg(ROBUST_LOSSES[1])).unwrap();
        "ftrl", 2, false, 2, Read::Outputs(&pred), Ftrl::new(ftrl_cfg()).unwrap();
        "sgd", 2, false, 2, Read::Outputs(&pred), Sgd::new(sgd_cfg()).unwrap();
        "pa", 2, false, 2, Read::Outputs(&pred), Pa::new(pa_cfg()).unwrap();
        "holt", 2, false, 2, Read::Outputs(&pred), Holt::new(holt_cfg()).unwrap();
        "kmeans", 0, false, 2, Read::Outputs(&pred), KMeans::new(kmeans_cfg()).unwrap();
        // The square of the distance to the summary a row is nearest to.
        "micro", 0, false, 2, Read::Loss(&|s, _| s.pred[1].powi(2)), Micro::new(micro_cfg()).unwrap();
        "ew_class", 1, true, 2, Read::Outputs(&pred), EwClass::new(ew_class_cfg()).unwrap();
        "seqtest", 2, false, 2, Read::Outputs(&pred), SeqTest::new(seqtest_cfg()).unwrap();
        "deco", 0, false, 2, Read::Outputs(&pred), Deco::new(deco_cfg()).unwrap();
        "ew_cov", 0, false, 2, Read::Outputs(&pred), EwCovModel::new(EwCovCfg {
            stats: vec![EwCovStat::Mean, EwCovStat::Cov, EwCovStat::Corr],
            lags: vec![],
            ..ew_cov_model_cfg()
        }).unwrap();
        // The row's log-likelihood, after the posteriors and the state.
        "hmm", 0, false, 2, Read::Loss(&|s, _| s.pred[5]), Hmm::new(hmm_cfg()).unwrap();
        "corrchange", 0, false, 2, Read::Outputs(&pred), CorrChange::new(corrchange_cfg()).unwrap();
        "bocpd", 0, false, 2, Read::Outputs(&pred), Bocpd::new(bocpd_cfg()).unwrap();
        "glm", 2, false, 2, Read::Outputs(&pred), Glm::new(glm_cfg()).unwrap();
        "hawkes", 2, false, 2, Read::Outputs(&pred), Hawkes::new(hawkes_cfg()).unwrap();
        "expectile", 2, false, 2, Read::Outputs(&pred), Expectile::new(expectile_cfg()).unwrap();
        "garch", 1, false, 2, Read::Outputs(&pred), Garch::new(GarchCfg { max_state_bytes: None, ..garch_cfg() }).unwrap();
        "dcc", 2, false, 2, Read::Outputs(&pred), Dcc::new(dcc_cfg()).unwrap();
        "realized", 2, false, 2, Read::Outputs(&pred), Realized::new(realized_cfg()).unwrap();
        "pca", 0, false, 2, Read::Outputs(&pred), StreamPca::new(pca_cfg()).unwrap();
        "power_variation", 2, false, 2, Read::Outputs(&pred), PowerVariation::new(power_variation_cfg()).unwrap();
        "tdigest", 2, false, 2, Read::Outputs(&pred), TDigestModel::new(tdigest_cfg()).unwrap();
        // Decayed: undecayed, a level's rank is a whole count of rows at some
        // of them, and any weight more reads the value past it.
        "ddsketch", 2, false, 2, Read::Outputs(&pred), DdSketchModel::new(DdSketchModelCfg { decay: decay(), ..ddsketch_cfg() }).unwrap();
        "ewm_moments", 0, false, 5, Read::Outputs(&pred), EwmMoments::new(ewm_moments_cfg()).unwrap();
        "ar", 2, false, 2, Read::Outputs(&pred), Ar::new(ar_cfg()).unwrap();
        // Without the frequency 0, whose power is 0 about the mean.
        "spectral", 2, false, 2, Read::Outputs(&pred), Spectral::new(SpectralCfg { frequencies: vec![0.2, 0.5], ..spectral_cfg() }).unwrap();
        "isotonic", 2, false, 2, Read::Outputs(&pred), Isotonic::new(isotonic_cfg()).unwrap();
        "vector_ar", 2, false, 2, Read::Outputs(&pred), VectorAr::new(vector_ar_cfg()).unwrap();
        "krls", 2, false, 2, Read::Outputs(&pred), Krls::new(krls_cfg()).unwrap();
        "dependence", 2, false, 2, Read::Outputs(&pred), Dependence::new(dependence_cfg()).unwrap();
        "bandit", 2, true, 2, Read::Outputs(&pred), Bandit::new(bandit_cfg()).unwrap();
        // One row a shingle: in a longer one the row is part of the next's.
        "random_cut_forest", 0, false, 2, Read::Loss(&|s, _| s.pred[0]), RandomCutForest::new(RandomCutForestCfg { shingle_size: 1, ..random_cut_forest_cfg() }).unwrap();
        "dist_fit", 1, false, 2, Read::Outputs(&pred), DistFit::new(dist_fit_cfg()).unwrap();
        "sarima", 2, false, 2, Read::Outputs(&pred), Sarima::new(sarima_cfg()).unwrap();
        "gmm", 0, false, 2, Read::Outputs(&pred), Gmm::new(GmmCfg { n_components: 1, ..gmm_cfg() }).unwrap();
        "knn_regressor", 2, false, 2, Read::Loss(&squared), KnnRegressor::new(knn_regressor_cfg()).unwrap();
        "knn_classifier", 1, true, 2, Read::Loss(&brier), KnnClassifier::new(knn_classifier_cfg()).unwrap();
        "fm", 2, false, 2, Read::Outputs(&pred), Fm::new(fm_cfg()).unwrap();
        "fm", 2, false, 2, Read::Outputs(&pred), Fm::new(fm_ffm_cfg()).unwrap();
        "fm", 2, true, 2, Read::Outputs(&pred), Fm::new(FmCfg { loss: FmLoss::Logistic, ..fm_cfg() }).unwrap();
        "dynamic_factor", 3, false, 2, Read::Outputs(&pred), DynamicFactor::new(DynamicFactorCfg { smooth_lag: None, ..dynamic_factor_cfg() }).unwrap();
        "multinomial", 1, true, 2, Read::Outputs(&pred), Multinomial::new(multinomial_cfg()).unwrap();
        "tobit", 2, false, 2, Read::Outputs(&pred), Tobit::new(tobit_cfg()).unwrap();
        "ordinal", 1, true, 2, Read::Outputs(&pred), Ordinal::new(ordinal_cfg()).unwrap();
    };
    // These write nothing a row; their fit is read from the model.
    all.push(light(
        "marginal",
        (2, false, 2, 1),
        || Marginal::new(marginal_cfg()).unwrap(),
        Read::Outputs(&|m: &Marginal, _| {
            (0..2 * K)
                .flat_map(|i| {
                    let p = m.pair(i / K, i % K);
                    [p.mean_x, p.var_x, p.mean_y, p.var_y, p.cov, p.corr, p.beta]
                })
                .collect()
        }),
    ));
    all.push(light(
        "rcov",
        (0, false, 2, 1),
        || Rcov::new(rcov_cfg()).unwrap(),
        Read::Outputs(&|m: &Rcov, _| m.estimate().rcov.unwrap_or(vec![f64::NAN; K * K])),
    ));
    all.extend(light_trees(1));
    all
}

/// How far a far value on a light row may move an output, over its spread: the
/// row's worth, `w d^order = 1/100` of a row's, where one ordinary row that
/// taught a fit all it knows would move it by about 1. An exactly weighted
/// fit moves by about 1e-4, that worth over the 29 rows its memory holds; the
/// most of the kinds not named is `bocpd`'s, 1.2e-3, and the least of the named
/// ones 0.24.
const LIGHT_MOVES: f64 = 0.01;

/// The same of a mean loss, over how far the row moves it at an ordinary
/// value. A row takes its draws, its slot or its place in a count whatever it
/// weighs, so two streams that differ in what is on it are two such draws,
/// each that far from the stream without it, and at most twice that apart.
const LIGHT_LOSS: f64 = 2.0;

/// The kinds that read a row whole whatever it weighs: most by their own
/// definition, which says what the weight is for, and five by a fault or an
/// open choice that a planned task takes up, as each says. A kind listed here
/// that no longer moves fails the test, so the list stays the ones that do.
const READS_ANY_WEIGHT: &[(&str, &str)] = &[
    ("garch", "the variance recursion is one step an observation; the weight scales its evidence"),
    ("dcc", "as garch, the correlation's recursion; the weight scales its evidence"),
    ("dynamic_factor", "a fault, a task planned: the filter updates at full precision whatever \
      the row weighs; the weight is in the statistics alone"),
    ("sarima", "the filter conditions on an observed value whatever it weighs"),
    ("ar", "an open choice, a task planned: the row's value is a regressor of the rows after \
      it, at their weights"),
    ("vector_ar", "as ar"),
    ("realized", "a fault, a task planned: a product of neighboring returns takes the later \
      one's weight, not the least"),
    ("power_variation", "as realized"),
    ("rcov", "every accepted return counts 1"),
    ("hawkes", "an event is a fact of the process: any weight above 0 learns it"),
    ("seqtest", "any weight above 0 is one trial, and only the value's sign is read"),
    ("corrchange", "a span is of rows, each counted whole"),
];

/// The kinds outside [`READS_ANY_WEIGHT`] whose outputs a light row moves by
/// more than [`LIGHT_MOVES`] at an ordinary value, by its place alone.
const COUNTS_ANY_ROW: &[(&str, &str)] = &[(
    "bocpd",
    "the recursion takes a step a row, and with it the hazard's chance of a break",
)];

/// The kinds that a run of light rows moves, faults not yet mended, each with
/// what 200 of them do to its mean loss over the 99 rows after. `amrules`,
/// `hat_regressor` and both `online_bagging_*` feed their drift detectors each
/// error at a weight of 1, so the run reads as a drift and a rule, subtree or
/// member that has seen those rows alone takes over. A new leaf of
/// `amf_regressor` takes the light row's target as its mean. A task is planned
/// for each cause.
const FORGETS_BY_LIGHT_ROWS: &[(&str, &str)] = &[
    ("amrules", "drops what it learned: 1.3 times the loss"),
    ("hat_regressor", "drops what it learned: predicts the wild targets"),
    ("online_bagging_regressor", "predicts the wild targets"),
    ("online_bagging_classifier", "up to 1.7 times the loss"),
    ("amf_regressor", "predicts the wild targets on some rows"),
];

/// Every kind outside `named` within the bound, and every one in it past; and
/// so by [`COUNTS_ANY_ROW`] at an ordinary value.
fn light_rows_teach_nothing(all: &[Moved], named: &[(&str, &str)]) {
    let mut wrong = Vec::new();
    let mut hold = |m: &Moved, what: &str, past: bool, listed: bool, by: String| {
        if past != listed {
            let is = if listed { "is named and does not move" } else { "moves" };
            wrong.push(format!("{} {is} by {what}: {by}", m.kind));
        }
    };
    for m in all {
        let (far, present) = (m.far.0, m.present.0);
        eprintln!("{:28} {far:.3e} at {:?}, {present:.3e} by its place", m.kind, m.far.1);
        let listed = |l: &[(&str, &str)]| l.iter().any(|(n, _)| *n == m.kind);
        let most = if read_by_loss(m.kind) {
            LIGHT_MOVES.max(LIGHT_LOSS * present)
        } else {
            LIGHT_MOVES
        };
        let by = format!("{far:.3e} at (weight, spreads, in) {:?}, past {most:.3e}", m.far.1);
        hold(m, "a far value", far > most, listed(named), by);
        if !read_by_loss(m.kind) && !listed(named) {
            let by = format!("{present:.3e} at weight {:e}", m.present.1);
            hold(m, "its place", present > LIGHT_MOVES, listed(COUNTS_ANY_ROW), by);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The kinds [`Read::Loss`] reads.
fn read_by_loss(kind: &str) -> bool {
    ["micro", "hmm", "random_cut_forest", "half_space_trees", "amrules"].contains(&kind)
        || ["amf_", "hat_", "arf_", "online_", "knn_"].iter().any(|p| kind.starts_with(p))
}

/// **What one row teaches goes to nothing with its weight**: far out in a
/// feature or a target at a weight of 1e-6, 1e-12 or 1e-100, it leaves every
/// kind's fit within [`LIGHT_MOVES`] (or [`LIGHT_LOSS`]) of the same row's at
/// an ordinary value, and that row the outputs within [`LIGHT_MOVES`] of the
/// stream without it. `fm` failed at 0.47 to 0.64: it started its targets
/// again.
#[test]
#[ignore = "extended: a second or more: sixteen streams of 600 rows for each of 65 kinds"]
fn a_far_row_of_next_to_no_weight_teaches_next_to_nothing() {
    let all = light_all();
    light_rows_teach_nothing(&all, READS_ANY_WEIGHT);
    // Every kind there is, but the bare accumulator, which is no model, and
    // `audit`, a record of the rows with no fit.
    for (variant, kind) in PROBED {
        assert!(
            ["ew_cov_accumulator", "audit"].contains(kind) || all.iter().any(|a| a.kind == *kind),
            "{variant}: add `{kind}` to `light_all` or `light_trees`"
        );
    }
}

/// The same of 200 such rows one after another on the kinds whose counts do
/// not decay, so that the rows before them still hold the memory.
#[test]
#[ignore = "extended: a second or more: sixteen streams of 600 rows for each tree"]
fn a_run_of_far_rows_of_next_to_no_weight_teaches_trees_next_to_nothing() {
    light_rows_teach_nothing(&light_trees(200), FORGETS_BY_LIGHT_ROWS);
}
