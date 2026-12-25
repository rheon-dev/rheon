// A row learned late counts as one row (PLAN 880).
//
// Under `label_clock` a row can be learned after younger rows. It arrives at
// its own weight times `age`, the decay between its time and the newest row
// learned, and `OnlineModel::hold_row_age` hands the model that decay, and
// the clock units it is over. In
// place its terms are `age · w` in `Σ λ^a w` and `age` in the count
// `Σ λ^a`, so the mean weight of rows all of weight 1 is 1 whatever order
// their labels come in. Counted whole at its decayed weight the row was a
// light one: at a half-life of 20 and labels up to 40 late the mean weight
// of unit rows read 0.69.

/// What a step is handed: features, targets and weight, under a name.
type Handed<'a> = (&'a str, &'a [f64], &'a [Option<f64>], f64);

/// A row as it is learned: its features, targets, clock step, weight, and
/// the decay it has already taken where it is late, over `late_by` clock
/// units. `p` and `own` are its own time and weight, for the definitions.
struct LateRow {
    x: Vec<f64>,
    y: Vec<Option<f64>>,
    d: f64,
    w: f64,
    age: Option<f64>,
    late_by: f64,
    p: f64,
    own: f64,
}

/// 240 rows in the order their labels come: labels up to two half-lives
/// late, a gap of ten steps at row 120, a zero-weight row every 13th, the
/// second target null every 7th. `weight` gives a row's own weight.
fn late_rows(weight: &dyn Fn(usize) -> f64) -> Vec<LateRow> {
    let mut s = 880_u64;
    let mut p = 0.0;
    let mut rows: Vec<_> = (0..240)
        .map(|i| {
            p += if i == 120 { 10.0 } else { 1.0 };
            let x = vec![lcg(&mut s) * 2.0, lcg(&mut s) + 0.5];
            let e = 0.4 * lcg(&mut s);
            let y0 = 1.0 + 0.8 * x[0] - 0.5 * x[1] + e;
            let y1 = (i % 7 != 3).then_some(-0.4 + 0.3 * x[0] + x[1] - e);
            let known = p + 20.0 * (lcg(&mut s) + 1.0);
            let w = if i % 13 == 5 { 0.0 } else { weight(i) };
            (known, p, x, vec![Some(y0), y1], w)
        })
        .collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut newest = rows[0].1;
    rows.into_iter()
        .map(|(_, p, x, y, own)| {
            let late = p < newest;
            let age = if late { decay().factor(newest - p) } else { 1.0 };
            let d = if late || own == 0.0 { 0.0 } else { p - newest };
            let late_by = (newest - p).max(0.0);
            if own > 0.0 {
                newest = newest.max(p);
            }
            LateRow {
                x,
                y,
                d,
                w: own * age,
                age: late.then_some(age),
                late_by,
                p,
                own,
            }
        })
        .collect()
}

/// `build()` over the rows, each target mapped by `target`, and what each
/// row was predicted.
fn learn_late<M: OnlineModel>(
    build: &dyn Fn() -> M,
    target: &dyn Fn(f64) -> f64,
    rows: &[LateRow],
) -> (M, Vec<Vec<f64>>) {
    let mut m = build();
    m.set_min_weight_kish(true);
    let targets = m.n_targets();
    let preds = rows
        .iter()
        .map(|r| {
            let y: Vec<_> = r.y[..targets].iter().map(|y| y.map(target)).collect();
            if let Some(age) = r.age {
                m.hold_row_age(age, r.late_by);
            }
            m.step(&r.x, &y, r.d, r.w).pred
        })
        .collect();
    (m, preds)
}

fn state_value<M: OnlineModel>(m: &M) -> rmpv::Value {
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    rmpv::decode::read_value(&mut bytes.as_slice()).unwrap()
}

/// Every number saved under `key`, wherever it sits in the state.
fn saved_under(v: &rmpv::Value, key: &str, out: &mut Vec<f64>) {
    match v {
        rmpv::Value::Map(m) => {
            for (k, v) in m {
                if k.as_str() == Some(key) {
                    match v {
                        rmpv::Value::Array(a) => out.extend(a.iter().filter_map(|v| v.as_f64())),
                        v => out.extend(v.as_f64()),
                    }
                }
                saved_under(v, key, out);
            }
        }
        rmpv::Value::Array(a) => a.iter().for_each(|v| saved_under(v, key, out)),
        _ => {}
    }
}

fn saved(v: &rmpv::Value, key: &str) -> Vec<f64> {
    let mut out = Vec::new();
    saved_under(v, key, &mut out);
    out
}

/// Whether a state writes `key`, wherever it sits.
fn holds_key(v: &rmpv::Value, key: &str) -> bool {
    match v {
        rmpv::Value::Map(m) => {
            m.iter().any(|(k, v)| k.as_str() == Some(key) || holds_key(v, key))
        }
        rmpv::Value::Array(a) => a.iter().any(|v| holds_key(v, key)),
        _ => false,
    }
}

/// What a state writes of the weights' unit once it is not 1.
const UNIT_KEYS: [&str; 5] = ["own_size", "prior_unit", "prior_tau", "unit", "sized"];

/// `Σ λ^(p a) w^q` over the rows that carry target `j` (every target, where
/// the model learns a row whole), each at its own time and weight: the
/// definition, no recursion.
fn decayed(rows: &[LateRow], j: usize, whole: bool, p: i32, q: i32) -> f64 {
    let newest = rows.iter().filter(|r| r.own > 0.0).map(|r| r.p).fold(0.0, f64::max);
    rows.iter()
        .filter(|r| r.own > 0.0)
        .filter(|r| if whole { r.y.iter().all(Option::is_some) } else { r.y[j].is_some() })
        .map(|r| decay().factor(newest - r.p).powi(p) * r.own.powi(q))
        .sum()
}

/// The contract over one model. `sums` names its saved sums, each `Σ λ^(p a)
/// w^q` for `(key, p, q)`; `mean` the key of its saved mean weight, and
/// `whole` whether a row that lacks a target teaches none.
struct LateCase<'a> {
    what: &'a str,
    target: &'a dyn Fn(f64) -> f64,
    mean: Option<&'a str>,
    sums: &'a [(&'a str, i32, i32)],
    whole: bool,
    /// How far a factor on the weights that is not a power of two may move a
    /// prediction.
    tol: f64,
}

fn holds_late<M: OnlineModel>(case: &LateCase<'_>, build: &dyn Fn() -> M) {
    let what = case.what;
    // Weights of 0 and 1: the mean weight is 1, so nothing of it is saved,
    // and each sum over the count is the sum over the weight, to the bit.
    let rows = late_rows(&|_| 1.0);
    assert!(rows.iter().filter(|r| r.age.is_some()).count() > 100);
    let (m, one) = learn_late(build, case.target, &rows);
    assert!(
        one.iter().flatten().filter(|p| p.is_finite()).count() > 60,
        "{what}: too few rows served"
    );
    let v = state_value(&m);
    for key in UNIT_KEYS {
        let held = saved(&v, key);
        assert!(held.is_empty(), "{what}: unit rows learned late saved {key} {held:?}");
    }
    for &(key, p, _) in case.sums {
        for (j, got) in saved(&v, key).into_iter().enumerate() {
            let want = decayed(&rows, j, case.whole, p, 0);
            assert!(
                (got / want - 1.0).abs() < 1e-12,
                "{what}: unit rows, {key}[{j}] {got} against {want}"
            );
        }
    }

    // Uneven weights: the mean and the sums are their definitions, each row
    // at its own time.
    let rows = late_rows(&scale_weight);
    let (m, one) = learn_late(build, case.target, &rows);
    let v = state_value(&m);
    if let Some(key) = case.mean {
        let got = saved(&v, key);
        assert!(!got.is_empty(), "{what}: uneven weights saved no {key}");
        for (j, got) in got.into_iter().enumerate() {
            let want = decayed(&rows, j, case.whole, 1, 1) / decayed(&rows, j, case.whole, 1, 0);
            assert!(
                (got / want - 1.0).abs() < 1e-12,
                "{what}: mean weight [{j}] {got} against {want}"
            );
        }
    }
    for &(key, p, q) in case.sums {
        let got = saved(&v, key);
        assert!(!got.is_empty(), "{what}: no {key}");
        for (j, got) in got.into_iter().enumerate() {
            let want = decayed(&rows, j, case.whole, p, q);
            assert!(
                (got / want - 1.0).abs() < 1e-12,
                "{what}: {key}[{j}] {got} against {want}"
            );
        }
    }

    // A factor on every weight moves no output.
    for c in [2f64.powi(-10), 2f64.powi(10), 1e-3, 1e3] {
        let exact = c.log2().fract() == 0.0;
        let (_, at) = learn_late(build, case.target, &late_rows(&|i| c * scale_weight(i)));
        for (i, (a, b)) in one.iter().zip(&at).enumerate() {
            for (j, (a, b)) in a.iter().zip(b).enumerate() {
                let same = a.to_bits() == b.to_bits()
                    || (a.is_nan() && b.is_nan())
                    || (!exact && (a - b).abs() <= case.tol * a.abs().max(1.0));
                assert!(same, "{what}: x{c} row {i} output {j}: {a} against {b}");
            }
        }
    }

    // The age is the next step's alone, whatever that step does with the
    // row: one that is refused, weighs nothing or lacks its targets.
    let targets = build().n_targets();
    let none = vec![None; targets];
    let full: Vec<_> = rows[0].y[..targets].iter().map(|y| y.map(case.target)).collect();
    let bad = vec![f64::NAN; rows[0].x.len()];
    let spent: [Handed<'_>; 4] = [
        ("refused", &bad, &full, 0.5),
        ("weightless", &rows[0].x, &full, 0.0),
        ("weight not a number", &rows[0].x, &full, f64::NAN),
        ("no target", &rows[0].x, &none, 0.5),
    ];
    for (how, x, y, w) in spent {
        let (mut held, _) = learn_late(build, case.target, &rows[..120]);
        let (mut plain, _) = learn_late(build, case.target, &rows[..120]);
        held.hold_row_age(0.5, HALFLIFE);
        // A row with no target still teaches a scaler its features, at its
        // age: the other model learns it so too, and drops the age by hand.
        if how == "no target" {
            plain.hold_row_age(0.5, HALFLIFE);
        }
        for (m, drop) in [(&mut held, false), (&mut plain, true)] {
            m.step(x, y, 0.0, w);
            if drop {
                m.hold_row_age(1.0, 0.0);
            }
            for r in rows[120..].iter().filter(|r| r.age.is_none()) {
                let y: Vec<_> = r.y[..targets].iter().map(|y| y.map(case.target)).collect();
                m.step(&r.x, &y, 1.0, r.own);
            }
        }
        assert_eq!(
            rmp_serde::to_vec_named(&held.state()).unwrap(),
            rmp_serde::to_vec_named(&plain.state()).unwrap(),
            "{what}: the age of a row that was {how} reached a later row"
        );
    }

    // A first row that is late reads its own weight, not its decayed one.
    for own in [1.0, 8.0] {
        let mut late = build();
        late.hold_row_age(0.5, HALFLIFE);
        late.step(&rows[0].x, &full, 0.0, 0.5 * own);
        let mut v = build();
        v.step(&rows[0].x, &full, 0.0, own);
        let (late, prompt) = (state_value(&late), state_value(&v));
        for key in UNIT_KEYS {
            let (late, prompt) = (saved(&late, key), saved(&prompt, key));
            assert_eq!(late, prompt, "{what}: a late first row's {key}");
        }
    }
}

fn plain(y: f64) -> f64 {
    y
}

/// **Every model that reads its rows' mean weight, or a count of them beside
/// their weight, counts a late row by its age.** The mean is `Σ λ^a w / Σ
/// λ^a` over the rows at their own times, exactly 1 at weights of 0 and 1,
/// which save none of it.
#[test]
fn a_late_row_counts_as_one_row() {
    let per_target = |what, sums, tol| LateCase {
        what,
        target: &plain,
        mean: Some("own_size"),
        sums,
        whole: false,
        tol,
    };
    for average in [false, true] {
        holds_late(&per_target("pa", &[], 1e-9), &|| pa_scaled(PaMode::Pa1, true, average));
    }
    for (schedule, learning_rate) in [
        (LearningRate::Constant, 0.02),
        (LearningRate::InvScaling { power: 0.25 }, 0.05),
        (LearningRate::AdaGrad, 0.1),
    ] {
        holds_late(&per_target("sgd", &[], 1e-9), &|| {
            Sgd::new(SgdCfg { schedule, learning_rate, ..sgd_cfg() }).unwrap()
        });
    }
    for (schedule, learning_rate) in [
        (LearningRate::Constant, 0.05),
        (LearningRate::InvScaling { power: 1.0 }, 1.0),
    ] {
        holds_late(&per_target("fm", &[], 1e-9), &|| {
            Fm::new(FmCfg { schedule, learning_rate, ..fm_cfg() }).unwrap()
        });
    }
    holds_late(&per_target("ftrl", &[], 1e-9), &|| Ftrl::new(ftrl_cfg()).unwrap());
    let ewridge = |c: EwRidgeCfg| EwRidge::new(EwRidgeCfg { min_weight: 0.0, ..c }).unwrap();
    holds_late(&per_target("ewridge", &[], 1e-9), &|| {
        ewridge(EwRidgeCfg {
            ridge: vec![2.0],
            ridge_scale: true,
            target_gaps: rheon_core::TargetGaps::OwnRows,
            ..ewridge_cfg()
        })
    });
    holds_late(&per_target("tobit", &[], 1e-9), &|| Tobit::new(tobit_cfg()).unwrap());
    for decay in [decay()] {
        for delta in [1.0, 25.0] {
            holds_late(
                &LateCase { mean: Some("mean"), whole: true, ..per_target("rls", &[], 1e-4) },
                &|| Rls::new(RlsCfg { decay, delta, min_weight: 0.0, ..rls_cfg() }).unwrap(),
            );
        }
        holds_late(
            &LateCase { mean: Some("unit"), whole: true, ..per_target("krls", &[], 1e-4) },
            &|| {
                Krls::new(KrlsCfg { gamma: Some(0.5), decay, ..krls_cfg() }).unwrap()
            },
        );
    }
}

/// `glm`'s ridge reads a target's own mean, under every form of its penalty,
/// and its gate the weights at their decay squared, `Σ λ^2a w`.
#[test]
fn a_late_row_counts_as_one_row_in_glm() {
    let case = |what, target| LateCase {
        what,
        target,
        mean: Some("own_size"),
        sums: &[("w_target_d2", 2, 1)],
        whole: false,
        tol: 1e-9,
    };
    let counts = |y: f64| y.abs().round();
    let amounts = |y: f64| y.max(0.0);
    for standardize in [None, Some(true)] {
        holds_late(&case("poisson", &counts), &|| {
            Glm::new(GlmCfg { standardize, ..glm_cfg() }).unwrap()
        });
        holds_late(&case("tweedie", &amounts), &|| {
            Glm::new(GlmCfg { family: GlmFamily::Tweedie, standardize, ..glm_cfg() }).unwrap()
        });
    }
}

/// `quantile`'s warm-up and its default floor read Kish's size of the rows,
/// `(Σ λ^a w)² / Σ λ^a w²`, and their count `Σ λ^a`: a late row takes its
/// decay once in each, whatever its weight.
#[test]
fn a_late_row_counts_as_one_row_in_quantile() {
    let sums = &[("wobs", 1, 1), ("nobs", 1, 0), ("wsq", 1, 2), ("vsq", 2, 2)];
    let build = || {
        let loss = ROBUST_LOSSES[1];
        Robust::new(RobustCfg { min_weight: 0.0, ..robust_cfg(loss) }).unwrap()
    };
    let case = LateCase {
        what: "quantile",
        target: &plain,
        mean: None,
        sums,
        whole: false,
        tol: 1e-6,
    };
    holds_late(&case, &build);
    for weight in [&(|_| 1.0) as &dyn Fn(usize) -> f64, &scale_weight] {
        let rows = late_rows(weight);
        let (m, _) = learn_late(&build, &plain, &rows);
        for j in 0..2 {
            let w = decayed(&rows, j, false, 1, 1);
            let want = w * w / decayed(&rows, j, false, 1, 2);
            let got = m.target_kish_obs(j);
            assert!((got / want - 1.0).abs() < 1e-12, "[{j}] {got} against {want}");
        }
    }
}

/// `huber`'s sum-scale ridge reads its rows' mean weight as `wobs / nobs`: a
/// late row is `age` in the count.
#[test]
fn a_late_row_counts_as_one_row_in_huber() {
    holds_late(
        &LateCase {
            what: "huber",
            target: &plain,
            mean: None,
            sums: &[("wobs", 1, 1), ("nobs", 1, 0)],
            whole: false,
            tol: 1e-9,
        },
        &|| {
            Robust::new(RobustCfg {
                ridge: 2.0,
                ridge_scale: true,
                min_weight: 0.0,
                ..robust_cfg(ROBUST_LOSSES[0])
            })
            .unwrap()
        },
    );
}

/// `glm`'s squares of the weights, `Σ λ^2a w²`, are kept from the first row
/// whose own weight is neither 0 nor 1: a late row of weight 1 starts none,
/// though it is handed at less, and what is kept is the definition.
#[test]
fn glm_keeps_squares_for_a_rows_own_weight() {
    let run = |weight: &dyn Fn(usize) -> f64| {
        let rows = late_rows(weight);
        let mut m = Glm::new(glm_cfg()).unwrap();
        for r in &rows {
            let y: Vec<_> = r.y.iter().map(|y| y.map(|y| y.abs().round())).collect();
            if let Some(age) = r.age {
                m.hold_row_age(age, r.late_by);
            }
            m.step(&r.x, &y, r.d, r.w);
        }
        let held = holds_key(&state_value(&m), "w_target_sq");
        m.set_min_weight_kish(true);
        let mut kish = Vec::new();
        assert!(m.target_kish_into(&mut kish));
        (rows, held, kish)
    };
    for (weight, kept) in [(&(|_| 1.0) as &dyn Fn(usize) -> f64, false), (&scale_weight, true)] {
        let (rows, held, kish) = run(weight);
        assert_eq!(held, kept);
        for (j, got) in kish.into_iter().enumerate() {
            let w = decayed(&rows, j, false, 1, 1);
            let want = w * w / decayed(&rows, j, false, 2, 2);
            assert!((got / want - 1.0).abs() < 1e-12, "[{j}] {got} against {want}");
        }
    }
}

/// The Tweedie's dispersion reads the share of its rows above 0 from two
/// counts, `[Σ λ^a 1(y > 0), Σ λ^a]` a target: a late row is `age` in both,
/// whatever its weight.
#[test]
fn a_late_row_counts_as_one_row_in_the_tweedies_zero_share() {
    let amounts = |y: f64| (y - 0.8).max(0.0);
    for weight in [&(|_| 1.0) as &dyn Fn(usize) -> f64, &scale_weight] {
        let rows = late_rows(weight);
        let (m, _) = learn_late(
            &|| {
                Glm::new(GlmCfg {
                    family: GlmFamily::Tweedie,
                    standardize: Some(true),
                    ..glm_cfg()
                })
                .unwrap()
            },
            &amounts,
            &rows,
        );
        let got = saved(&state_value(&m), "tweedie_pos");
        assert_eq!(got.len(), 4, "two targets' counts");
        let newest = rows.iter().filter(|r| r.own > 0.0).map(|r| r.p).fold(0.0, f64::max);
        for (j, got) in got.chunks(2).enumerate() {
            let count = |above: bool| -> f64 {
                rows.iter()
                    .filter(|r| r.own > 0.0)
                    .filter(|r| r.y[j].is_some_and(|y| !above || amounts(y) > 0.0))
                    .map(|r| decay().factor(newest - r.p))
                    .sum()
            };
            let (pos, all) = (count(true), count(false));
            assert!(pos > 0.1 * all && pos < 0.9 * all, "zeros and amounts both");
            for (got, want) in got.iter().zip([pos, all]) {
                assert!((got / want - 1.0).abs() < 1e-12, "[{j}] {got} against {want}");
            }
        }
    }
}

/// `multinomial` and `ordinal` read their priors at the rows' mean weight
/// and their standard errors at `Σ λ^2a w² / Σ λ^2a w`.
#[test]
fn a_late_row_counts_as_one_row_in_the_classifiers() {
    let class = |y: f64| f64::from(y > 0.6);
    let case = |what| LateCase {
        what,
        target: &class,
        mean: Some("own_size"),
        sums: &[("w_d2", 2, 1)],
        whole: false,
        tol: 1e-9,
    };
    holds_late(&case("multinomial"), &|| Multinomial::new(multinomial_cfg()).unwrap());
    holds_late(&case("ordinal"), &|| Ordinal::new(ordinal_cfg()).unwrap());
}

/// The first map saved under `key`, wherever it sits in the state.
fn part<'a>(v: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    match v {
        rmpv::Value::Map(m) => m.iter().find_map(|(k, v)| {
            if k.as_str() == Some(key) && !v.is_nil() { Some(v) } else { part(v, key) }
        }),
        rmpv::Value::Array(a) => a.iter().find_map(|v| part(v, key)),
        _ => None,
    }
}

/// One number saved under `key` in `v`, which holds it once.
fn one(v: &rmpv::Value, key: &str) -> f64 {
    let got = saved(v, key);
    assert_eq!(got.len(), 1, "{key}: {got:?}");
    got[0]
}

/// `Σ f(age) g(w)` over the rows above weight 0, whatever targets they
/// carry, each at its own time and weight.
fn over_rows(rows: &[LateRow], f: impl Fn(f64) -> f64, g: impl Fn(f64) -> f64) -> f64 {
    let newest = rows.iter().filter(|r| r.own > 0.0).map(|r| r.p).fold(0.0, f64::max);
    rows.iter().filter(|r| r.own > 0.0).map(|r| f(newest - r.p) * g(r.own)).sum()
}

fn near(got: f64, want: f64, what: &str) {
    assert!((got / want - 1.0).abs() < 1e-12, "{what}: {got} against {want}");
}

/// **A standardizing fit's warm-up counts a late row as the row it is.** Its
/// Kish count, `(Σw)² / Σw²` undecayed, says how many rows the feature scales
/// are known from: a row told of late is one of them, at its own weight. Its
/// row's weight, `Σ λ^a w / Σ λ^a`, takes the row at its age in both sums,
/// and is exactly 1 at weights of 0 and 1.
#[test]
fn a_late_row_counts_as_one_row_in_the_scalers_warm_up() {
    fn warm_up<M: OnlineModel>(what: &str, build: &dyn Fn() -> M) {
        for (unit, weight) in [(true, &(|_| 1.0) as &dyn Fn(usize) -> f64), (false, &scale_weight)]
        {
            let rows = late_rows(weight);
            // Short of the switch, which ends the count, and past it.
            for n in [20, rows.len()] {
                let rows = &rows[..n];
                assert!(rows.iter().filter(|r| r.age.is_some()).count() >= n / 4);
                let v = state_value(&learn_late(build, &plain, rows).0);
                let warm = part(&v, "warmup").expect(what);
                let switched = holds_key(warm, "switched")
                    && matches!(part(warm, "switched"), Some(rmpv::Value::Boolean(true)));
                assert_eq!(switched, n > 20, "{what}: {n} rows");
                if !switched {
                    near(one(warm, "w"), over_rows(rows, |_| 1.0, |w| w), what);
                    near(one(warm, "w2"), over_rows(rows, |_| 1.0, |w| w * w), what);
                }
                let of_rows = one(warm, "rows");
                near(of_rows, over_rows(rows, |a| decay().factor(a), |_| 1.0), what);
                let scaler = one(part(&v, "scaler").expect(what), "w_sum");
                near(scaler, over_rows(rows, |a| decay().factor(a), |w| w), what);
                if unit {
                    assert!((scaler - of_rows).abs() < 1e-14 * scaler, "{what}: a unit row");
                }
            }
        }
    }
    warm_up("pa", &|| pa_scaled(PaMode::Pa1, true, false));
    warm_up("sgd", &|| Sgd::new(SgdCfg { standardize: true, ..sgd_cfg() }).unwrap());
    warm_up("ftrl", &|| Ftrl::new(FtrlCfg { standardize: true, ..ftrl_cfg() }).unwrap());
}

/// **`sgd`'s level is the undecayed mean of the target's rows**, `Σ w y /
/// Σ w`, while it takes the running mean's step: a late row enters it at its
/// own weight, and so does it the count its precision is read from. The
/// features are held at 0, so the intercept is the level alone.
#[test]
fn a_late_row_counts_as_one_row_in_sgds_level() {
    for weight in [&(|_| 1.0) as &dyn Fn(usize) -> f64, &scale_weight] {
        let mut rows = late_rows(weight);
        rows.truncate(80);
        rows.iter_mut().for_each(|r| r.x.fill(0.0));
        assert!(rows.iter().filter(|r| r.age.is_some()).count() > 30);
        let build = || Sgd::new(SgdCfg { target_spread: true, ..sgd_cfg() }).unwrap();
        let (m, _) = learn_late(&build, &plain, &rows);
        let v = state_value(&m);
        let level = part(&v, "level").expect("a level a target");
        let (w, w2) = (saved(level, "w"), saved(level, "w2"));
        assert_eq!((w.len(), w2.len()), (2, 2));
        assert!(!holds_key(level, "done"), "the level is still the mean's");
        for j in 0..2 {
            let of = |g: &dyn Fn(f64, f64) -> f64| -> f64 {
                rows.iter().filter_map(|r| r.y[j].map(|y| g(r.own, y))).sum()
            };
            near(w[j], of(&|w, _| w), "level.w");
            near(w2[j], of(&|w, _| w * w), "level.w2");
            let got = m.coefficients()[j][0];
            let want = of(&|w, y| w * y) / of(&|w, _| w);
            assert!((got - want).abs() < 1e-12, "level [{j}] {got} against {want}");
        }
    }
}

/// `kmeans` floors its metric at a share of a slower memory's variance, at
/// eight times the half-life: a late row is discounted by its age at that
/// memory's decay, where it was at the model's. The memory starts at five
/// times the median weight of its first five rows, each at its own.
#[test]
fn a_late_row_ages_at_kmeans_own_slow_memory() {
    let even = |_| 1.0;
    let uneven = |i: usize| 0.6 + (i as f64 * 0.618_033_988_749_895).fract();
    for weight in [&even as &dyn Fn(usize) -> f64, &uneven] {
        let mut rows = late_rows(weight);
        rows.retain(|r| r.own > 0.0);
        // Late rows among the five that start it, and after them.
        assert!(rows[..5].iter().any(|r| r.age.is_some()));
        let build = || KMeans::new(KMeansCfg { n_features: 2, ..kmeans_cfg() }).unwrap();
        let v = state_value(&learn_late(&build, &plain, &rows).0);
        let slow = |a: f64| Decay::Halflife(8.0 * HALFLIFE).factor(a);
        let newest = |r: &[LateRow]| r.iter().map(|r| r.p).fold(0.0, f64::max);
        let mut first: Vec<f64> = rows[..5].iter().map(|r| r.own).collect();
        first.sort_by(f64::total_cmp);
        let start = 5.0 * first[2] * slow(newest(&rows) - newest(&rows[..5]));
        let rest = |g: &dyn Fn(&LateRow) -> f64| -> f64 {
            rows[5..].iter().map(|r| slow(newest(&rows) - r.p) * r.own * g(r)).sum()
        };
        let want = start + rest(&|_| 1.0);
        let starts: Vec<f64> = rows[..5].iter().map(|r| r.own).collect();
        assert_eq!(saved(&v, "start_w"), [&starts[..], &starts[..]].concat());
        for (i, got) in saved(&v, "w_long").into_iter().enumerate() {
            near(got, want, "w_long");
            let mut x: Vec<f64> = rows[..5].iter().map(|r| r.x[i]).collect();
            x.sort_by(f64::total_cmp);
            let mean = (start * x[2] + rest(&|r| r.x[i])) / want;
            let got = saved(&v, "mean_long")[i];
            assert!((got - mean).abs() < 1e-12, "mean_long [{i}] {got} against {mean}");
        }
    }
}
