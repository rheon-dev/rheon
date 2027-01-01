//! `Bank::summary` and `Bank::describe` (docs/PLAN.md task 35): what each
//! stream has been fed, kept with the state. The contract is that the
//! numbers are the frame's -- counted and averaged over the rows routed to
//! the group, undecayed, with the models' own notion of a usable value --
//! that chunking cannot move a bit of them, that they survive the file and
//! ignore `predict`, and that a file whose summary is not its spec's is
//! refused rather than reported.

use rheon_codec::BankFiles;
use rheon_polars::rheon_core::ClockValue;
use rheon_polars::{Bank, GroupKey, ModelKind, Spec, Stream};

/// A group key, as a reader is narrowed to it.
fn key(g: &str) -> GroupKey {
    GroupKey(Some(g.into()))
}
use polars::prelude::*;

/// The input bound the models apply (`rheon_core::INPUT_BOUND`): a
/// magnitude beyond it is "missing", as a NaN or an infinity is.
fn usable(v: f64) -> bool {
    v.is_finite() && v.abs() <= rheon_polars::rheon_core::INPUT_BOUND
}

fn spec(json: &str) -> Spec {
    serde_json::from_str(json).unwrap()
}

/// The specs every test runs: a grouped, weighted, sessioned ridge whose
/// session changes reset it (so `resets == session_changes +
/// clock_backwards`); a ridge without a session (so `resets ==
/// clock_backwards`); an `ew_cov` (unsupervised: no target rows in
/// `describe`); an `ew_class` on a string label (counts only for the
/// label); a ridge on the row-count clock (no clock range); and a
/// comparison, whose one "target" is the comparison's own difference of
/// residuals.
///
/// `make_df` steps the clock back by 3 within a session on purpose, so the
/// summary's `clock_backwards` count has something to count. The default
/// policy refuses that step, so every clocked spec starts over at it
/// (`restart_after_step_back = 0`, with no step back a late row).
fn specs() -> Vec<Spec> {
    vec![
        spec(
            r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"], "clock": "t",
                "session": "sess", "session_gap": "reset", "weight": "w",
                "group": "g", "half_life": 10.0, "gap_cap": 30.0,
                "restart_after_step_back": 0}"#,
        ),
        spec(
            r#"{"name": "r", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"], "clock": "t",
                "group": "g",
                "half_life": 10.0, "gap_cap": 30.0,
                "restart_after_step_back": 0}"#,
        ),
        spec(
            r#"{"name": "c", "model": {"type": "ew_cov"},
                "targets": ["x0"], "features": ["x0", "x1", "y"], "clock": "t",
                "group": "g", "half_life": 10.0, "gap_cap": 30.0,
                "restart_after_step_back": 0}"#,
        ),
        spec(
            r#"{"name": "k", "model": {"type": "ew_class", "classes": ["up", "down"],
                "precision_prior": 1.0},
                "targets": ["lbl"], "features": ["x0", "x1"], "clock": "t",
                "group": "g", "half_life": 10.0, "gap_cap": 30.0,
                "restart_after_step_back": 0}"#,
        ),
        spec(
            r#"{"name": "n", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x1"], "group": "g",
                "half_life": 10.0}"#,
        ),
        spec(
            r#"{"name": "s", "model": {"type": "seqtest", "a": "m", "b": "r"},
                "targets": ["y"], "features": [], "group": "g", "clock": "t",
                "gap_cap": 30.0,
                "restart_after_step_back": 0}"#,
        ),
    ]
}

/// Two interleaved groups. `x0` has every kind of missing value -- null,
/// NaN, infinity, a magnitude beyond the bound -- `y` and `lbl` have nulls,
/// `w` has zeros (accepted, weight nothing) and nulls (skipped), the clock
/// steps back now and then, and the session changes twice per group with
/// the clock jumping forward as it does.
fn make_df(n: usize) -> DataFrame {
    let mut s = 97u64;
    let mut lcg = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut group: Vec<String> = Vec::new();
    let mut t: Vec<f64> = Vec::new();
    let mut sess: Vec<String> = Vec::new();
    let mut x0: Vec<Option<f64>> = Vec::new();
    let mut x1: Vec<f64> = Vec::new();
    let mut y: Vec<Option<f64>> = Vec::new();
    let mut w: Vec<Option<f64>> = Vec::new();
    let mut lbl: Vec<Option<String>> = Vec::new();
    let mut clocks = [0.0f64, 0.0];
    let mut counts = [0usize, 0];
    for i in 0..n {
        let g = i % 2;
        let k = counts[g];
        counts[g] += 1;
        group.push(format!("g{g}"));
        let session = k * 3 / (n / 2).max(1);
        if k > 0 && k * 3 % (n / 2).max(1) < 3 && session > 0 {
            clocks[g] += 500.0; // a new session starts well after the last
        } else if k % 41 == 40 {
            clocks[g] -= 3.0; // a step back within the session
        } else {
            clocks[g] += 1.0 + lcg().abs() * 5.0;
        }
        t.push(clocks[g]);
        sess.push(format!("s{session}"));
        let (a, b) = (lcg(), lcg());
        x0.push(match k % 100 {
            17 => None,
            29 => Some(f64::NAN),
            31 => Some(f64::INFINITY),
            37 => Some(1e300),
            _ => Some(a),
        });
        x1.push(b);
        y.push((k % 23 != 7).then(|| if g == 0 { 2.0 * a - b } else { -a } + 0.01 * lcg()));
        w.push(match k % 100 {
            13 | 63 => Some(0.0),
            19 => None,
            _ => Some(0.5 + lcg().abs()),
        });
        lbl.push((k % 11 != 3).then(|| if a + b > 0.0 { "up" } else { "down" }.to_string()));
    }
    // A count for `glm`'s Poisson family: `y`'s size, rounded.
    let cnt: Vec<Option<f64>> = y
        .iter()
        .map(|v| v.map(|v| (3.0 * v).abs().round()))
        .collect();
    df!("g" => group, "t" => t, "sess" => sess, "x0" => x0, "x1" => x1,
        "y" => y, "cnt" => cnt, "w" => w, "lbl" => lbl)
    .unwrap()
}

/// `df` through `bank` in `n_chunks` near-equal chunks, stacked.
fn feed(bank: &mut Bank, df: &DataFrame, n_chunks: usize) -> DataFrame {
    let n = df.height();
    let step = n.div_ceil(n_chunks);
    let mut acc: Option<DataFrame> = None;
    let mut i = 0;
    while i < n {
        let chunk = df.slice(i as i64, step.min(n - i));
        let out = DataFrame::new(chunk.height(), bank.fit_predict(&chunk).unwrap()).unwrap();
        match &mut acc {
            Some(a) => {
                a.vstack_mut(&out).unwrap();
            }
            None => acc = Some(out),
        }
        i += chunk.height();
    }
    acc.unwrap()
}

fn f64s(df: &DataFrame, name: &str) -> Vec<Option<f64>> {
    df.column(name).unwrap().f64().unwrap().iter().collect()
}

/// A count column, an `Int64` as every count of every frame, read back as
/// the `u64` the bank keeps it in.
fn u64s(df: &DataFrame, name: &str) -> Vec<Option<u64>> {
    df.column(name)
        .unwrap()
        .i64()
        .unwrap()
        .iter()
        .map(|v| v.map(|v| u64::try_from(v).expect("a count is never negative")))
        .collect()
}

/// A text column -- or an `Enum`, as `describe`'s `role` is -- as strings.
fn strs(df: &DataFrame, name: &str) -> Vec<Option<String>> {
    df.column(name)
        .unwrap()
        .cast(&DataType::String)
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .map(|s| s.map(str::to_string))
        .collect()
}

/// A frame's single row for `group`.
fn row_of(df: &DataFrame, group: &str) -> DataFrame {
    let got = df
        .filter(&df.column("group").unwrap().str().unwrap().equal(group))
        .unwrap();
    assert_eq!(got.height(), 1, "one row for {group}:\n{df}");
    got
}

fn assert_same(want: &DataFrame, got: &DataFrame, what: &str) {
    assert!(want.equals_missing(got), "{what}:\nwant {want}\ngot  {got}");
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1e-300)
}

/// What one group of one spec should report, worked out from the frame
/// the plain way: a pass over the group's rows in frame order.
struct Oracle {
    fed: u64,
    processed: u64,
    learned: u64,
    zero_weight: u64,
    weight_sum: f64,
    clock: Option<(f64, f64)>,
    session_changes: u64,
    backwards: u64,
    resets: u64,
    /// Per input column, features then targets then weight.
    columns: Vec<ColumnOracle>,
}

/// Count, nulls, mean, std, min, max of one column's usable values.
type ColumnOracle = (u64, u64, Option<f64>, Option<f64>, Option<f64>, Option<f64>);

fn oracle(df: &DataFrame, s: &Spec, group: &str, reset_on: &str) -> Oracle {
    let gs = strs(df, "g");
    let rows: Vec<usize> = (0..df.height())
        .filter(|&i| gs[i].as_deref() == Some(group))
        .collect();
    let col = |name: &str| -> Vec<f64> {
        if name == "lbl" {
            // The class index, as the bank extracts a label.
            strs(df, name)
                .iter()
                .map(|v| match v.as_deref() {
                    Some("up") => 0.0,
                    Some("down") => 1.0,
                    _ => f64::NAN,
                })
                .collect()
        } else {
            f64s(df, name)
                .iter()
                .map(|v| v.unwrap_or(f64::NAN))
                .collect()
        }
    };
    let features: Vec<Vec<f64>> = s.features.iter().map(|c| col(c)).collect();
    let targets: Vec<Vec<f64>> = s.targets.iter().map(|c| col(c)).collect();
    let weight: Option<Vec<f64>> = s.weight.as_deref().map(col);
    let clock: Option<Vec<f64>> = s.clock.as_deref().map(col);
    let sess = strs(df, "sess");
    let mut o = Oracle {
        fed: 0,
        processed: 0,
        learned: 0,
        zero_weight: 0,
        weight_sum: 0.0,
        clock: None,
        session_changes: 0,
        backwards: 0,
        resets: 0,
        columns: Vec::new(),
    };
    let (mut prev_clock, mut prev_sess): (Option<f64>, Option<&str>) = (None, None);
    for &i in &rows {
        o.fed += 1;
        let accept = features.iter().all(|f| usable(f[i]))
            && weight.as_ref().map(|w| usable(w[i])).unwrap_or(true);
        // A row of weight 0 counts in no clock and in no session rule (hard
        // rule 9): its clock is in the range, and nothing else.
        let zero = weight.as_ref().is_some_and(|w| w[i] == 0.0);
        let session_changed = match (s.session.as_deref(), prev_sess) {
            (Some(_), Some(p)) => !zero && sess[i].as_deref() != Some(p),
            _ => false,
        };
        let below = match (clock.as_ref().map(|c| c[i]), prev_clock) {
            (Some(c), Some(p)) => !zero && c < p,
            _ => false,
        };
        let backwards = below && !session_changed;
        o.session_changes += u64::from(session_changed);
        o.backwards += u64::from(backwards);
        o.resets += u64::from(match reset_on {
            "both" => session_changed || backwards,
            "backwards" => backwards,
            _ => false,
        });
        if let Some(c) = clock.as_ref().map(|c| c[i]) {
            o.clock = Some(o.clock.map_or((c, c), |(lo, hi)| (lo.min(c), hi.max(c))));
            if !zero {
                prev_clock = Some(c);
            }
        }
        if s.session.is_some() && !zero {
            prev_sess = sess[i].as_deref();
        }
        if accept {
            o.processed += 1;
            let w = weight.as_ref().map(|w| w[i]).unwrap_or(1.0);
            o.weight_sum += w;
            if w == 0.0 {
                o.zero_weight += 1;
            } else if targets.is_empty() || targets.iter().any(|t| usable(t[i])) {
                o.learned += 1;
            }
        }
    }
    for c in features.iter().chain(&targets).chain(&weight) {
        let ok: Vec<f64> = rows.iter().map(|&i| c[i]).filter(|v| usable(*v)).collect();
        let n = ok.len() as f64;
        let stats = if ok.is_empty() {
            (None, None, None, None)
        } else {
            let mean = ok.iter().sum::<f64>() / n;
            let m2 = ok.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>();
            let std = (ok.len() >= 2).then(|| (m2 / (n - 1.0)).sqrt());
            let min = ok.iter().copied().fold(f64::INFINITY, f64::min);
            let max = ok.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (Some(mean), std, Some(min), Some(max))
        };
        o.columns.push((
            ok.len() as u64,
            rows.len() as u64 - ok.len() as u64,
            stats.0,
            stats.1,
            stats.2,
            stats.3,
        ));
    }
    o
}

#[test]
fn summary_and_describe_are_the_frame_s_numbers() {
    let df = make_df(700);
    let specs = specs();
    let mut bank = Bank::new(specs.clone()).unwrap();
    let out = feed(&mut bank, &df, 5);

    // Every group actually met the events the fixture promises.
    let m_all = bank.summary(0, None).unwrap();
    assert!(
        u64s(&m_all, "session_changes")
            .iter()
            .all(|v| v == &Some(2))
    );
    assert!(
        u64s(&m_all, "clock_backwards")
            .iter()
            .all(|v| v.unwrap() >= 5)
    );
    assert!(
        u64s(&m_all, "rows_zero_weight")
            .iter()
            .all(|v| v.unwrap() >= 5)
    );
    assert!(
        u64s(&m_all, "rows_skipped")
            .iter()
            .all(|v| v.unwrap() >= 10)
    );

    for (si, s) in specs.iter().enumerate() {
        let reset_on = match s.name.as_str() {
            "m" => "both",
            "n" => "never",
            _ => "backwards",
        };
        let summary = bank.summary(si, None).unwrap();
        assert_eq!(
            summary.get_column_names(),
            [
                "group",
                "rows_fed",
                "rows_processed",
                "rows_skipped",
                "rows_learned",
                "rows_zero_weight",
                "weight_sum",
                "clock_min",
                "clock_max",
                "clock_last",
                "session_changes",
                "clock_backwards",
                "resets",
                "solve_failures",
                "refit_given_up",
                // Adaptive refits that filled their room unsettled (PLAN 815).
                "refit_at_room",
                // Under `label_clock` (task 341); 0 elsewhere.
                "labels_missing",
                "labels_dropped",
                // Under `label_clock` with a window (PLAN 670); 0 elsewhere.
                "labels_outside_window",
                // Under a delay (task 672); null elsewhere.
                "label_max_age",
                // A window a file of an earlier version keyed by label time,
                // still inside it (PLAN 670's transition); false elsewhere.
                "label_window_inherited",
                // Under group_close = ["idle"] (PLAN 707); null elsewhere.
                "groups_closed_idle",
                // Under group_close = ["flag"] (PLAN 709); null elsewhere.
                "groups_closed_flag",
                "close_flags_ignored",
                // The trees' and the rules' changes on a drift (PLAN 819);
                // null where the model keeps none.
                "n_replaced",
                "n_dropped",
                // The rows `fm`'s bound held back; null elsewhere.
                "n_passed_over",
                // The breaks `bocpd` found by a run its `prune_below` alone
                // drops; null elsewhere.
                "n_recovered",
                // The rows its byte cap took a run on that the tolerance
                // would have kept.
                "n_capped",
                // What `outlier_threshold` took out; null where it does not
                // judge the features, or the targets.
                "outlier_rows_feature",
                "outlier_weight_feature",
                "outlier_rows_target",
                "outlier_weight_target",
                // The readiness statistics (docs/WARMUP-AND-CONVERGENCE.md §3).
                "settled_frac",
                "weight_sum_settled",
                "error_inflation",
                "support_coef_min",
                "support_coef_min_feature",
                "n_coef"
            ]
        );
        assert_eq!(summary.height(), 2, "{}: one row per group", s.name);
        let describe = bank.describe(si, None).unwrap();
        assert_eq!(
            describe.get_column_names(),
            [
                "group",
                "column",
                "role",
                "count",
                "unusable_count",
                "mean",
                "std",
                "min",
                "max"
            ]
        );
        for g in ["g0", "g1"] {
            let want = if s.name == "s" {
                // The comparison's target is not a column of the frame: it
                // is `|resid_b| - |resid_a|`, worked out from the two
                // sides' output, null where either side did not predict.
                let side = |name: &str| -> Vec<f64> {
                    out.column(name)
                        .unwrap()
                        .struct_()
                        .unwrap()
                        .field_by_name("resid_y")
                        .unwrap()
                        .f64()
                        .unwrap()
                        .iter()
                        .map(|v| v.unwrap_or(f64::NAN))
                        .collect()
                };
                let (a, b) = (side("m"), side("r"));
                let diff: Vec<f64> = a.iter().zip(&b).map(|(x, y)| y.abs() - x.abs()).collect();
                let df2 = df
                    .clone()
                    .with_column(Column::new("y".into(), diff))
                    .unwrap()
                    .clone();
                oracle(&df2, s, g, reset_on)
            } else {
                oracle(&df, s, g, reset_on)
            };
            let row = row_of(&summary, g);
            let what = format!("{} / {g}", s.name);
            let u = |c: &str| u64s(&row, c)[0];
            let f = |c: &str| f64s(&row, c)[0];
            assert_eq!(u("rows_fed"), Some(want.fed), "{what}: rows_fed");
            assert_eq!(
                u("rows_processed"),
                Some(want.processed),
                "{what}: processed"
            );
            assert_eq!(
                u("rows_skipped"),
                Some(want.fed - want.processed),
                "{what}: skipped"
            );
            assert_eq!(u("rows_learned"), Some(want.learned), "{what}: learned");
            assert_eq!(
                u("rows_zero_weight"),
                Some(want.zero_weight),
                "{what}: zero weight"
            );
            assert!(
                close(f("weight_sum").unwrap(), want.weight_sum),
                "{what}: weight_sum {:?} vs {}",
                f("weight_sum"),
                want.weight_sum
            );
            assert_eq!(f("clock_min"), want.clock.map(|c| c.0), "{what}: clock_min");
            assert_eq!(f("clock_max"), want.clock.map(|c| c.1), "{what}: clock_max");
            assert_eq!(
                u("session_changes"),
                Some(want.session_changes),
                "{what}: session_changes"
            );
            assert_eq!(
                u("clock_backwards"),
                Some(want.backwards),
                "{what}: backwards"
            );
            assert_eq!(u("resets"), Some(want.resets), "{what}: resets");
            // `last_clock` is what `groups` reports, and null on a row count.
            let groups = &bank.groups()[si];
            let (_, rows_seen, last_clock) = groups
                .iter()
                .find(|(k, _, _)| k.as_str() == Some(g))
                .unwrap();
            assert_eq!(
                f("clock_last"),
                last_clock.map(ClockValue::seconds),
                "{what}: last_clock"
            );
            assert_eq!(u("rows_processed"), Some(*rows_seen), "{what}: rows_seen");

            // The columns, in spec order: features, targets, weight -- with
            // an unsupervised model's mirrored target left out and a label
            // column's numbers withheld.
            let d = describe
                .filter(&describe.column("group").unwrap().str().unwrap().equal(g))
                .unwrap();
            let mut expect: Vec<(&str, &str, usize)> = Vec::new(); // (column, role, oracle index)
            let (nf, nt) = (s.features.len(), s.targets.len());
            for (j, c) in s.features.iter().enumerate() {
                expect.push((c, "feature", j));
            }
            if !s.model.is_unsupervised() {
                for (j, c) in s.targets.iter().enumerate() {
                    expect.push((c, "target", nf + j));
                }
            }
            if let Some(w) = &s.weight {
                expect.push((w, "weight", nf + nt));
            }
            assert_eq!(d.height(), expect.len(), "{what}: describe rows\n{d}");
            let (cols, roles) = (strs(&d, "column"), strs(&d, "role"));
            let (count, nulls) = (u64s(&d, "count"), u64s(&d, "unusable_count"));
            let (mean, std, min, max) = (
                f64s(&d, "mean"),
                f64s(&d, "std"),
                f64s(&d, "min"),
                f64s(&d, "max"),
            );
            for (r, (name, role, oi)) in expect.iter().enumerate() {
                let w = &want.columns[*oi];
                let what = format!("{what} / {name}");
                assert_eq!(cols[r].as_deref(), Some(*name), "{what}: name");
                assert_eq!(roles[r].as_deref(), Some(*role), "{what}: role");
                assert_eq!(count[r], Some(w.0), "{what}: count");
                assert_eq!(nulls[r], Some(w.1), "{what}: nulls");
                if s.name == "k" && *role == "target" {
                    assert!(w.0 > 0);
                    assert_eq!((mean[r], std[r], min[r], max[r]), (None, None, None, None));
                    continue;
                }
                let same = |got: Option<f64>, want: Option<f64>| match (got, want) {
                    (Some(a), Some(b)) => close(a, b),
                    (a, b) => a == b,
                };
                assert!(
                    same(mean[r], w.2),
                    "{what}: mean {:?} vs {:?}",
                    mean[r],
                    w.2
                );
                assert!(same(std[r], w.3), "{what}: std {:?} vs {:?}", std[r], w.3);
                assert_eq!(min[r], w.4, "{what}: min");
                assert_eq!(max[r], w.5, "{what}: max");
            }
        }
    }
    // Every kind of missing value in `x0` was seen as a null.
    let d = bank.describe(0, Some(&[key("g0")])).unwrap();
    let x0 = d
        .filter(&d.column("column").unwrap().str().unwrap().equal("x0"))
        .unwrap();
    assert!(u64s(&x0, "unusable_count")[0].unwrap() >= 4 * 3);
    assert!(
        f64s(&x0, "max")[0].unwrap() <= 1.0,
        "1e300 and inf were not counted"
    );
}

#[test]
fn chunking_cannot_move_a_bit() {
    let df = make_df(700);
    let specs = specs();
    let mut banks: Vec<Bank> = [1usize, 7, 350]
        .iter()
        .map(|&n| {
            let mut b = Bank::new(specs.clone()).unwrap();
            feed(&mut b, &df, n);
            b
        })
        .collect();
    // ... nor feeding the same rows through `fit_predict` one at a time.
    let mut single = Bank::new(specs.clone()).unwrap();
    for i in 0..df.height() {
        single.fit_predict(&df.slice(i as i64, 1)).unwrap();
    }
    banks.push(single);
    let bits = |d: &DataFrame| -> Vec<Vec<Option<u64>>> {
        d.columns()
            .iter()
            .filter(|c| c.dtype() == &DataType::Float64)
            .map(|c| {
                c.f64()
                    .unwrap()
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect()
            })
            .collect()
    };
    for (si, spec) in specs.iter().enumerate() {
        let (s0, d0) = (
            banks[0].summary(si, None).unwrap(),
            banks[0].describe(si, None).unwrap(),
        );
        for b in &banks[1..] {
            let (s, d) = (b.summary(si, None).unwrap(), b.describe(si, None).unwrap());
            assert_same(&s0, &s, &format!("{}: summary", spec.name));
            assert_same(&d0, &d, &format!("{}: describe", spec.name));
            assert_eq!(bits(&s0), bits(&s), "{}: summary bits", spec.name);
            assert_eq!(bits(&d0), bits(&d), "{}: describe bits", spec.name);
        }
    }
}

#[test]
fn the_file_carries_it_and_a_re_save_is_the_same_bytes() {
    let df = make_df(700);
    let specs = specs();
    let mut bank = Bank::new(specs.clone()).unwrap();
    feed(&mut bank, &df.slice(0, 500), 4);
    let bytes = bank.save_bytes().unwrap();
    let mut restored = Bank::load_bytes(&bytes, Some(&specs)).unwrap();
    for (si, spec) in specs.iter().enumerate() {
        assert_same(
            &bank.summary(si, None).unwrap(),
            &restored.summary(si, None).unwrap(),
            &format!("{}: summary after load", spec.name),
        );
        assert_same(
            &bank.describe(si, None).unwrap(),
            &restored.describe(si, None).unwrap(),
            &format!("{}: describe after load", spec.name),
        );
    }
    // A loaded bank saves to the same bytes: nothing is lost or reordered
    // on the way through the file.
    assert_eq!(restored.save_bytes().unwrap(), bytes, "re-save");
    // And both continue as one stream would have.
    let tail = df.slice(500, 200);
    let out_a = bank.fit_predict(&tail).unwrap();
    let out_b = restored.fit_predict(&tail).unwrap();
    for (a, b) in out_a.iter().zip(&out_b) {
        assert!(
            a.as_materialized_series()
                .equals_missing(b.as_materialized_series()),
            "{}: output after load",
            a.name()
        );
    }
    for (si, spec) in specs.iter().enumerate() {
        assert_same(
            &bank.summary(si, None).unwrap(),
            &restored.summary(si, None).unwrap(),
            &format!("{}: summary continued", spec.name),
        );
        assert_same(
            &bank.describe(si, None).unwrap(),
            &restored.describe(si, None).unwrap(),
            &format!("{}: describe continued", spec.name),
        );
    }
    assert_eq!(
        bank.save_bytes().unwrap(),
        restored.save_bytes().unwrap(),
        "the two banks are the same file"
    );
    // Whole-stream counts agree with the fed frame.
    let s = bank.summary(0, None).unwrap();
    assert_eq!(
        u64s(&s, "rows_fed").iter().map(|v| v.unwrap()).sum::<u64>(),
        700
    );
}

#[test]
fn predict_moves_nothing_and_an_unseen_group_or_empty_bank_is_empty() {
    let df = make_df(300);
    let specs = specs();
    let mut bank = Bank::new(specs.clone()).unwrap();
    feed(&mut bank, &df.slice(0, 200), 2);
    let before: Vec<(DataFrame, DataFrame)> = (0..specs.len())
        .map(|si| {
            (
                bank.summary(si, None).unwrap(),
                bank.describe(si, None).unwrap(),
            )
        })
        .collect();
    bank.predict(&df.slice(200, 100)).unwrap();
    for (si, (s, d)) in before.iter().enumerate() {
        assert_same(s, &bank.summary(si, None).unwrap(), "summary after predict");
        assert_same(
            d,
            &bank.describe(si, None).unwrap(),
            "describe after predict",
        );
    }
    // Narrowed to a group; a group never seen; a spec out of range.
    assert_eq!(bank.summary(0, Some(&[key("g1")])).unwrap().height(), 1);
    assert_eq!(bank.describe(0, Some(&[key("g1")])).unwrap().height(), 4);
    assert_eq!(bank.summary(0, Some(&[key("zzz")])).unwrap().height(), 0);
    assert_eq!(bank.describe(0, Some(&[key("zzz")])).unwrap().height(), 0);
    assert!(
        bank.summary(6, None)
            .unwrap_err()
            .contains("index 6 is out of range")
    );
    assert!(
        bank.describe(6, None)
            .unwrap_err()
            .contains("index 6 is out of range")
    );
    let empty = Bank::new(specs).unwrap();
    let s = empty.summary(0, None).unwrap();
    assert_eq!(s.height(), 0);
    assert_eq!(s.width(), 39);
    let d = empty.describe(0, None).unwrap();
    assert_eq!(d.height(), 0);
    assert_eq!(d.width(), 9);
}

#[test]
fn a_group_of_skipped_rows_is_fed_and_not_processed() {
    let df = make_df(100);
    let mut bank = Bank::new(specs()).unwrap();
    let skipped = df
        .slice(0, 10)
        .lazy()
        .with_columns([lit(NULL).cast(DataType::Float64).alias("x0")])
        .collect()
        .unwrap();
    bank.fit_predict(&skipped).unwrap();
    for si in [0, 1, 2, 3] {
        let s = bank.summary(si, None).unwrap();
        for g in ["g0", "g1"] {
            let r = row_of(&s, g);
            assert_eq!(u64s(&r, "rows_fed")[0], Some(5));
            assert_eq!(u64s(&r, "rows_processed")[0], Some(0));
            assert_eq!(u64s(&r, "rows_skipped")[0], Some(5));
            assert_eq!(u64s(&r, "rows_learned")[0], Some(0));
            assert_eq!(f64s(&r, "weight_sum")[0], Some(0.0));
            assert!(f64s(&r, "clock_min")[0].is_some(), "the clock still moved");
        }
        let d = bank.describe(si, Some(&[key("g0")])).unwrap();
        let x0 = d
            .filter(&d.column("column").unwrap().str().unwrap().equal("x0"))
            .unwrap();
        assert_eq!(u64s(&x0, "count")[0], Some(0));
        assert_eq!(u64s(&x0, "unusable_count")[0], Some(5));
        assert_eq!(f64s(&x0, "mean")[0], None);
        assert_eq!(f64s(&x0, "min")[0], None);
    }
}

#[test]
fn a_saved_summary_that_is_not_its_spec_s_is_refused_and_none_stays_none() {
    let df = make_df(120);
    let specs = specs();
    let mut bank = Bank::new(specs.clone()).unwrap();
    feed(&mut bank, &df, 3);
    let bytes = bank.save_bytes().unwrap();
    let refused = |mutate: &dyn Fn(&mut rheon_polars::DataSummary, &mut u64), what: &str| {
        let mut st = Stream::new(&specs[0]).unwrap().save();
        // Start from a real summary: a freshly built stream's would pass.
        let live = Bank::load_bytes(&bytes, Some(&specs)).unwrap();
        let live = live.summary(0, Some(&[key("g0")])).unwrap();
        st.persisted.rows_seen = u64s(&live, "rows_processed")[0].unwrap();
        let mut summary = st.persisted.summary.clone().unwrap();
        summary.rows_fed = u64s(&live, "rows_fed")[0].unwrap();
        // Make the columns consistent with `rows_fed` first, and give it a
        // clock range to halve.
        for c in &mut summary.columns {
            c.nulls = summary.rows_fed;
        }
        summary.rows_learned = 0;
        (summary.clock_min, summary.clock_max) =
            (Some(ClockValue::F64(0.0)), Some(ClockValue::F64(1.0)));
        assert!(
            Stream::restore(&specs[0], &{
                let mut ok = st.clone();
                ok.persisted.summary = Some(summary.clone());
                ok
            })
            .is_ok(),
            "the starting point passes"
        );
        mutate(&mut summary, &mut st.persisted.rows_seen);
        st.persisted.summary = Some(summary);
        let err = Stream::restore(&specs[0], &st).err().unwrap_or_default();
        assert!(
            err.contains("the data summary of spec \"m\" could not have come from its rows"),
            "{what}: {err:?}"
        );
    };
    refused(
        &|s, _| s.columns.pop().map(|_| ()).unwrap(),
        "a column short",
    );
    refused(&|s, _| s.columns.push(Default::default()), "a column over");
    refused(
        &|s, rows_seen| s.rows_fed = *rows_seen - 1,
        "fewer fed than processed",
    );
    refused(
        &|s, rows_seen| s.rows_learned = *rows_seen + 1,
        "more learned than processed",
    );
    refused(&|s, _| s.weight_sum = f64::NAN, "a NaN weight sum");
    refused(&|s, _| s.weight_sum = -1.0, "a negative weight sum");
    refused(&|s, _| s.clock_min = None, "half a clock range");
    refused(
        &|s, _| {
            (s.clock_min, s.clock_max) = (Some(ClockValue::F64(2.0)), Some(ClockValue::F64(1.0)))
        },
        "a backwards clock range",
    );
    refused(&|s, _| s.resets = s.rows_fed + 1, "more resets than rows");
    refused(
        &|s, _| s.columns[0].nulls += 1,
        "a column with a row too many",
    );
    refused(
        &|s, _| s.columns[1].m2 = f64::INFINITY,
        "an infinite moment",
    );

    // A file from before the summary existed restores as `None` (the
    // frozen 0.1.x and schema-2 fixtures feed such a bank on and check that
    // `None` it stays: `tests/state_v1.rs`, `tests/state_schema2.rs`).
    let mut st = Stream::new(&specs[0]).unwrap().save();
    st.persisted.summary = None;
    let stream = Stream::restore(&specs[0], &st).unwrap();
    assert!(stream.summary().is_none());
    assert!(stream.save().persisted.summary.is_none());
}

/// A saved file with a bit flipped, `b`: refused as it is, by the checksum
/// it ends with, and returned sealed again where the flip is before the
/// checksum's entry (its last 19 bytes), so the checks behind the checksum
/// -- what a file edited and sealed on purpose meets -- are swept too.
fn sealed_again(b: &[u8], pos: usize, specs: &[Spec]) -> Vec<u8> {
    let err = Bank::load_bytes(b, Some(specs))
        .err()
        .expect("a flipped bit is refused by the checksum");
    // A flip in the checksum's own key or marker leaves a file that does
    // not end with one, which its header refuses, as damaged or cut.
    assert!(
        err.contains("damaged") || err.contains("cut short"),
        "{err}"
    );
    if pos < b.len() - 19 {
        rheon_polars::reseal(b)
    } else {
        b.to_vec()
    }
}

/// Every prefix of a state file, and every one of a spread of bit flips,
/// is either loaded or refused with an error -- never a panic -- and what
/// loads can be read and saved again.
#[test]
#[ignore = "extended: a grid: every prefix and a third of the bytes flipped (3.1 s)"]
fn truncated_and_bit_flipped_files_are_refused_or_loaded_never_panic() {
    let df = make_df(60);
    // One small spec so every prefix length can be tried.
    let specs = vec![spec(
        r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
            "targets": ["y"], "features": ["x0"], "clock": "t", "weight": "w",
            "group": "g", "half_life": 10.0, "gap_cap": 30.0}"#,
    )];
    let mut bank = Bank::new(specs.clone()).unwrap();
    feed(&mut bank, &df, 2);
    let bytes = bank.save_bytes().unwrap();
    let survives = |b: &[u8], what: &str| {
        if let Ok(mut loaded) = Bank::load_bytes(b, Some(&specs)) {
            // Loaded: usable and re-saveable, whatever the bytes were.
            let _ = loaded.summary(0, None).unwrap();
            let _ = loaded.describe(0, None).unwrap();
            let _ = loaded.last_row(0, None).unwrap();
            let _ = loaded.groups();
            loaded
                .save_bytes()
                .unwrap_or_else(|e| panic!("{what}: re-save: {e}"));
            // And *learnable*: a flipped length header in a model's vectors
            // loaded until the review of 2026-09-18 (B3) and panicked on the
            // first row's indexing. An error is fine; a panic is not.
            let _ = loaded.fit_predict(&df.slice(0, 1));
        }
    };
    let mut loaded_short = 0;
    for n in 0..bytes.len() {
        if Bank::load_bytes(&bytes[..n], Some(&specs)).is_ok() {
            loaded_short += 1;
        }
        survives(&bytes[..n], &format!("prefix {n}"));
    }
    assert_eq!(loaded_short, 0, "a truncated file must not load");
    let mut loaded_flipped = 0;
    for pos in (0..bytes.len()).step_by(3) {
        for bit in [0, 3, 7] {
            let mut b = bytes.clone();
            b[pos] ^= 1 << bit;
            let b = sealed_again(&b, pos, &specs);
            if b != bytes && Bank::load_bytes(&b, Some(&specs)).is_ok() {
                loaded_flipped += 1;
            }
            survives(&b, &format!("byte {pos} bit {bit}"));
        }
    }
    // Most of the file is `f64` payload, where a flipped bit is a slightly
    // different but consistent state and loads; a flip in the framing --
    // the magic, a length, a type tag -- is refused. Both must happen for
    // the sweep to have tested anything.
    let tried = bytes.len().div_ceil(3) * 3;
    assert!(
        loaded_flipped > 0 && loaded_flipped < tried,
        "{loaded_flipped} of {tried} loaded"
    );
    // Still the same bank after all that.
    assert_eq!(bank.save_bytes().unwrap(), bytes);
}

/// The same sweep for every model kind, thinned -- every 7th prefix and a
/// flip every 5th byte -- where it ran on one `ewridge` spec (docs/PLAN.md
/// task 111): each kind's state has its own framing, lengths and nested
/// accumulators, and a panic in any of them on a corrupt file is the same
/// defect. Held to `ModelKind::KINDS`, so a new kind cannot be left out.
#[test]
#[ignore = "extended: a grid of corruptions for every kind (22 s); the thinned sweep below stays"]
fn every_model_kind_refuses_or_loads_a_corrupt_file_never_panics() {
    every_kind_refuses_or_loads_corruption(7, 5);
}

/// The sweep above, thinned again for the essentials (docs/TESTING.md, "Two
/// tiers"): every 97th prefix and a flip every 151st byte (and every nil, as
/// above), still reaching each kind's framing and its payload both, as the
/// assertions require.
#[test]
fn every_model_kind_refuses_or_loads_a_thinned_corruption_never_panics() {
    every_kind_refuses_or_loads_corruption(97, 151);
}

/// Every `prefix_step`-th prefix of each kind's state file is refused, and
/// bit 0 or bit 7 flipped at every `flip_step`-th byte is refused or loads
/// into a bank that reads, saves and learns without a panic.
fn every_kind_refuses_or_loads_corruption(prefix_step: usize, flip_step: usize) {
    let df = make_df(60);
    // (kind, model, targets, features, half-life): what runs on `make_df`.
    let kinds: &[(&str, &str, &str, &str, bool)] = &[
        (
            "ewridge",
            r#"{"type": "ewridge", "ridge": 1e-6}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "lasso",
            r#"{"type": "lasso", "penalties": [0.1]}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "kalman",
            r#"{"type": "kalman", "coef_half_life": 100.0}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "huber",
            r#"{"type": "huber"}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "quantile",
            r#"{"type": "quantile", "quantile": 0.5}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "ftrl",
            r#"{"type": "ftrl", "loss": "squared"}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "ew_cov",
            r#"{"type": "ew_cov", "stats": ["mean", "var"]}"#,
            "[]",
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "sgd",
            r#"{"type": "sgd", "learning_rate": 0.01}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "fm",
            r#"{"type": "fm", "n_factors": 3, "fields": ["a", "b"]}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        // Its start's buffer, or the fit and its information once the start
        // commits.
        (
            "tobit",
            r#"{"type": "tobit", "left": 0.0}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "pa",
            r#"{"type": "pa"}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        ("holt", r#"{"type": "holt"}"#, r#"["y"]"#, "[]", true),
        (
            "rls",
            r#"{"type": "rls"}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "kmeans",
            r#"{"type": "kmeans", "n_clusters": 2, "warm_rows": 10}"#,
            "[]",
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "micro",
            r#"{"type": "micro", "eps": 1.0}"#,
            "[]",
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "ew_class",
            r#"{"type": "ew_class", "classes": ["up", "down"], "precision_prior": 1.0}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        ("seqtest", r#"{"type": "seqtest"}"#, r#"["y"]"#, "[]", false),
        (
            "marginal",
            r#"{"type": "marginal"}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        ("deco", r#"{"type": "deco"}"#, "[]", r#"["x0", "x1"]"#, true),
        (
            "rcov",
            r#"{"type": "rcov", "block_rows": 100}"#,
            "[]",
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "hmm",
            r#"{"type": "hmm", "n_components": 2, "precision_prior": 0.1}"#,
            "[]",
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "corrchange",
            r#"{"type": "corrchange", "window_rows": 20}"#,
            "[]",
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "bocpd",
            r#"{"type": "bocpd"}"#,
            "[]",
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "audit",
            r#"{"type": "audit", "pairs": true, "distinct_cap": 8}"#,
            "[]",
            r#"["x0", "x1"]"#,
            false,
        ),
        // Its refit's buffer part full when the file is saved.
        (
            "glm",
            r#"{"type": "glm", "refit_rows": 400}"#,
            r#"["cnt"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "gmm",
            r#"{"type": "gmm", "n_components": 1}"#,
            "[]",
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "hawkes",
            r#"{"type": "hawkes", "kernel_decays": [0.5, 2.0]}"#,
            r#"["y"]"#,
            "[]",
            true,
        ),
        // Its refit's buffer part full when the file is saved.
        (
            "expectile",
            r#"{"type": "expectile", "expectile": 0.8, "refit_rows": 400}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        // Lee and Mykland's ring part full when the file is saved.
        (
            "realized",
            r#"{"type": "realized", "lm_window_rows": 600}"#,
            r#"["y"]"#,
            "[]",
            true,
        ),
        // Its rings and a raw return held when the file is saved.
        (
            "power_variation",
            r#"{"type": "power_variation", "terms": [{"name": "rv", "powers": [2.0]}, {"name": "bv", "powers": [1.0, 1.0], "normalize": true}, {"name": "lrv", "kernel": "parzen", "bandwidth": 4, "center": true}, {"name": "sub", "powers": [2.0], "scale": 3}]}"#,
            r#"["y"]"#,
            "[]",
            true,
        ),
        // Saved after its start, a t's shape beside the process.
        (
            "garch",
            r#"{"type": "garch", "dist": "t", "warm_rows": 50}"#,
            r#"["y"]"#,
            "[]",
            false,
        ),
        // Saved after its margins' start and its own: two GARCH margins,
        // the targets, Q and its sensitivities.
        (
            "dcc",
            r#"{"type": "dcc", "asymmetric": true, "margin_warm_rows": 50, "warm_rows": 50}"#,
            r#"["y", "x0"]"#,
            "[]",
            true,
        ),
        // Its directions started, the last kept one beside the emitted.
        (
            "pca",
            r#"{"type": "pca", "n_components": 1}"#,
            r#"["x0"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        // Saved past its merges, its buffer part full.
        (
            "tdigest",
            r#"{"type": "tdigest", "compression": 10, "quantiles": [0.1, 0.4, 0.9]}"#,
            r#"["y"]"#,
            "[]",
            false,
        ),
        // A clock window part full, its ring and both stores.
        (
            "ddsketch",
            r#"{"type": "ddsketch", "quantiles": [0.1, 0.4, 0.9], "window_size": 40}"#,
            r#"["y"]"#,
            "[]",
            false,
        ),
        // A lag's buffer and the standard errors' moments in the file.
        (
            "ewm_moments",
            r#"{"type": "ewm_moments", "emit_se": true, "kind": {"rho1": "standardized"},
                "terms": {"m3": {"x0": 3}, "rho1": {"x0": 1, "x1@1": 1}}}"#,
            "[]",
            r#"["x0", "x1"]"#,
            true,
        ),
        // Its transforms at two periods.
        (
            "spectral",
            r#"{"type": "spectral", "periods": [8.0, 3.0]}"#,
            r#"["y"]"#,
            "[]",
            true,
        ),
        // A clock window part full under a decay: its ring, each target's
        // sorted rows and the decay's origin.
        (
            "isotonic",
            r#"{"type": "isotonic", "window_size": 40, "increasing": false}"#,
            r#"["y"]"#,
            r#"["x0"]"#,
            true,
        ),
        // Its rings full and its fits solved.
        (
            "ar",
            r#"{"type": "ar", "lags": [1, 2], "ridge": 0.01}"#,
            r#"["y"]"#,
            r#"["x0"]"#,
            true,
        ),
        // Its ring full, its fit solved and its test read.
        (
            "vector_ar",
            r#"{"type": "vector_ar", "lags": 2, "causality": [{"caused": ["y"]}]}"#,
            r#"["y", "x1"]"#,
            r#"["x0"]"#,
            true,
        ),
        (
            "krls",
            r#"{"type": "krls", "max_atoms": 20, "emit_n_atoms": true}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        // Binned MI + windowed rank correlations: tables, ring, and counters.
        (
            "dependence",
            r#"{"type": "dependence", "measures": ["mi", "spearman", "kendall", "xi"], "bins": 6, "bin_warm_rows": 12, "window_rows": 30}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "bandit",
            r#"{"type": "bandit", "arms": ["up", "down"], "policy": "linucb", "alpha": 1.0, "ridge": 1.0, "seed": 7}"#,
            r#"["y", "lbl"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "half_space_trees",
            r#"{"type": "half_space_trees", "n_trees": 2, "height": 3, "window_rows": 12, "seed": 7}"#,
            "[]",
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "hoeffding_tree_classifier",
            r#"{"type": "hoeffding_tree_classifier", "classes": ["up", "down"], "grace_period": 15.0, "delta": 0.01}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "hoeffding_tree_regressor",
            r#"{"type": "hoeffding_tree_regressor", "grace_period": 15.0, "delta": 0.01}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "amf_classifier",
            r#"{"type": "amf_classifier", "classes": ["up", "down"], "n_estimators": 3, "seed": 7}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "amf_regressor",
            r#"{"type": "amf_regressor", "n_estimators": 3, "seed": 7}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "hat_classifier",
            r#"{"type": "hat_classifier", "classes": ["up", "down"], "seed": 7}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "hat_regressor",
            r#"{"type": "hat_regressor", "seed": 7}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "sgt_classifier",
            r#"{"type": "sgt_classifier", "classes": ["up", "down"]}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "sgt_regressor",
            r#"{"type": "sgt_regressor"}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "amrules",
            r#"{"type": "amrules"}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "arf_classifier",
            r#"{"type": "arf_classifier", "classes": ["up", "down"]}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "arf_regressor",
            r#"{"type": "arf_regressor"}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        // A clock window part full under a decay, the RBF: its ring of
        // rows and stamps, each target's weight and the decay's origin.
        (
            "knn_regressor",
            r#"{"type": "knn_regressor", "window_size": 40, "n_neighbors": 6, "aggregation": "rbf", "smoothing": 0.01}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "knn_classifier",
            r#"{"type": "knn_classifier", "classes": ["up", "down"], "window_rows": 30, "weights": "distance"}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "multinomial",
            r#"{"type": "multinomial", "classes": ["down", "up"]}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "ordinal",
            r#"{"type": "ordinal", "classes": ["down", "up"], "link": "probit"}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            true,
        ),
        (
            "online_bagging_classifier",
            r#"{"type": "online_bagging_classifier", "classes": ["up", "down"], "base": {"type": "hoeffding_tree_classifier"}, "n_models": 3}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "online_bagging_regressor",
            r#"{"type": "online_bagging_regressor", "base": {"type": "hoeffding_tree_regressor"}, "n_models": 3}"#,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "online_boosting_classifier",
            r#"{"type": "online_boosting_classifier", "classes": ["up", "down"], "base": {"type": "hoeffding_tree_classifier"}, "n_models": 3}"#,
            r#"["lbl"]"#,
            r#"["x0", "x1"]"#,
            false,
        ),
        (
            "random_cut_forest",
            r#"{"type": "random_cut_forest", "n_trees": 2, "tree_size": 8, "shingle_size": 2, "seed": 7}"#,
            "[]",
            r#"["x0", "x1"]"#,
            false,
        ),
        // A family fit on a target alone: its state saved after its start.
        (
            "dist_fit",
            r#"{"type": "dist_fit", "quantiles": [0.1, 0.9], "es_levels": [0.05]}"#,
            r#"["y"]"#,
            "[]",
            true,
        ),
        // Its starts accepted under a loose bound, its runs stepping.
        (
            "sarima",
            // The bound loose: this checks the plumbing, not the accuracy, which the oracle tests
            // hold at the default max_se.
            r#"{"type": "sarima", "order": [1, 0, 1], "seasonal_order": [1, 0, 0, 4],
                "max_se": 1000.0}"#,
            r#"["y"]"#,
            r#"["x0"]"#,
            false,
        ),
        // Three series on one factor: its start's buffer, or its filter, EM
        // statistics and smoother once the start is accepted.
        (
            "dynamic_factor",
            r#"{"type": "dynamic_factor", "n_factors": 1, "smooth_lag": 2}"#,
            r#"["y", "x0", "x1"]"#,
            "[]",
            false,
        ),
    ];
    let mut seen = Vec::new();
    for &(kind, model, targets, features, half_life) in kinds {
        let specs = vec![sweep_spec(kind, model, targets, features, half_life)];
        let mut bank = Bank::new(specs.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"));
        let _ = feed(&mut bank, &df, 2);
        let bytes = bank.save_bytes().unwrap();
        let survives = |b: &[u8], what: &str| {
            if let Ok(mut loaded) = Bank::load_bytes(b, Some(&specs)) {
                let _ = loaded.summary(0, None).unwrap();
                let _ = loaded.describe(0, None).unwrap();
                let _ = loaded.last_row(0, None).unwrap();
                let _ = loaded.groups();
                loaded
                    .save_bytes()
                    .unwrap_or_else(|e| panic!("{kind}, {what}: re-save: {e}"));
                let _ = loaded.fit_predict(&df.slice(0, 1));
            }
        };
        for n in (0..bytes.len()).step_by(prefix_step) {
            assert!(
                Bank::load_bytes(&bytes[..n], Some(&specs)).is_err(),
                "{kind}: a file cut at {n} of {} loaded",
                bytes.len()
            );
        }
        // Bit 0 and bit 7 of every `flip_step`-th byte, and bit 7 of every
        // nil (`0xc0`, which it turns into the integer 64): the spec the file
        // carries reads each of its optional fields through a visitor that
        // takes a number as it takes the value, and only a flipped nil gets
        // a number there, at a byte no stride picks out.
        let mut flips: Vec<(usize, u32)> = (0..bytes.len())
            .step_by(flip_step)
            .flat_map(|p| [(p, 0), (p, 7)])
            .collect();
        flips.extend(
            (0..bytes.len())
                .filter(|&p| bytes[p] == 0xc0 && p % flip_step != 0)
                .map(|p| (p, 7)),
        );
        let (mut loaded_flipped, mut tried) = (0, 0);
        for (pos, bit) in flips {
            let mut b = bytes.clone();
            b[pos] ^= 1 << bit;
            let b = sealed_again(&b, pos, &specs);
            tried += 1;
            if Bank::load_bytes(&b, Some(&specs)).is_ok() {
                loaded_flipped += 1;
            }
            survives(&b, &format!("byte {pos} bit {bit}"));
        }
        assert!(
            loaded_flipped > 0 && loaded_flipped < tried,
            "{kind}: {loaded_flipped} of {tried} flipped files loaded"
        );
        seen.push(kind);
    }
    seen.sort_unstable();
    let mut all = ModelKind::KINDS.to_vec();
    all.sort_unstable();
    assert_eq!(seen, all, "every ModelKind needs a spec here");
}

/// The sweep's spec of `kind`: grouped on `make_df`'s clock, weighted
/// where the kind takes a fractional weight, with a half-life where asked.
fn sweep_spec(kind: &str, model: &str, targets: &str, features: &str, half_life: bool) -> Spec {
    let half_life = if half_life {
        r#", "half_life": 10.0"#
    } else {
        ""
    };
    // `rcov` closes its block at each session; the others run grouped.
    let close = if kind == "rcov" {
        r#", "session": "sess", "group_close": "session""#
    } else {
        ""
    };
    // `seqtest` counts every learned row as one trial, `rcov` sums
    // returns, `audit` counts every row, and `random_cut_forest` accepts
    // only 0/1 weights: none takes a fractional weight.
    let weight = if matches!(kind, "seqtest" | "rcov" | "audit" | "random_cut_forest") {
        ""
    } else {
        r#", "weight": "w""#
    };
    let s = spec(&format!(
        r#"{{"name": "m", "model": {model}, "targets": {targets}, "features": {features},
            "clock": "t", "group": "g", "gap_cap": 30.0{weight}{half_life}{close}}}"#
    ));
    assert_eq!(s.model.kind_name(), kind);
    s
}

/// The first value named `name` in a decoded state, depth first.
fn field<'a>(v: &'a mut rmpv::Value, name: &str) -> &'a mut rmpv::Value {
    fn find<'a>(v: &'a mut rmpv::Value, name: &str) -> Option<&'a mut rmpv::Value> {
        match v {
            rmpv::Value::Map(m) => {
                if let Some(i) = m.iter().position(|(k, _)| k.as_str() == Some(name)) {
                    return Some(&mut m[i].1);
                }
                m.iter_mut().find_map(|(_, x)| find(x, name))
            }
            rmpv::Value::Array(a) => a.iter_mut().find_map(|x| find(x, name)),
            _ => None,
        }
    }
    find(v, name).unwrap_or_else(|| panic!("no {name} in the state"))
}

/// Item `i` of a decoded list.
fn item(v: &mut rmpv::Value, i: usize) -> &mut rmpv::Value {
    let rmpv::Value::Array(a) = v else {
        panic!("not a list: {v}")
    };
    &mut a[i]
}

/// A decoded list's items.
fn items(v: &mut rmpv::Value) -> &mut Vec<rmpv::Value> {
    let rmpv::Value::Array(a) = v else {
        panic!("not a list: {v}")
    };
    a
}

/// Sets `name` in a decoded map, adding it where the file left it out.
fn set(v: &mut rmpv::Value, name: &str, to: rmpv::Value) {
    let rmpv::Value::Map(m) = v else {
        panic!("not a map: {v}")
    };
    match m.iter_mut().find(|(k, _)| k.as_str() == Some(name)) {
        Some((_, x)) => *x = to,
        None => m.push((rmpv::Value::from(name), to)),
    }
}

/// A file edited past what its checks behind the checksum held (review
/// 2026-12-05, IMP-12 and IMP-24; PLAN 632), each value one no stream
/// writes, sealed again so only those checks stand between it and the next
/// row: refused at load, never a hang, a double free or a panic, while the
/// file as saved loads. Each case was a load, a panic or a hang on 2.1.0.
#[test]
fn a_crafted_value_behind_the_checksum_is_refused_at_load() {
    use rmpv::Value as V;
    let df = make_df(60);
    type Edit = fn(&mut V);
    let rcf = r#"{"type": "random_cut_forest", "n_trees": 2, "tree_size": 8, "shingle_size": 2, "seed": 7}"#;
    let sarima = r#"{"type": "sarima", "order": [1, 0, 1], "seasonal_order": [1, 0, 0, 4]}"#;
    let dcc = r#"{"type": "dcc", "asymmetric": true, "margin_warm_rows": 50, "warm_rows": 50}"#;
    let marginal = r#"{"type": "marginal", "bins": 4, "bin_warm_rows": 10}"#;
    let kalman = r#"{"type": "kalman", "coef_half_life": 100.0}"#;
    let cases: &[(&str, &str, &str, &str, &str, bool, Edit)] = &[
        // Two live slots on one leaf of count 1: the second's forget freed
        // the leaf and its parent again, and the free list handed one node
        // out twice.
        (
            "rcf slots",
            "random_cut_forest",
            rcf,
            "[]",
            r#"["x0", "x1"]"#,
            false,
            |v| {
                let map = items(field(item(field(v, "trees"), 0), "slot_leaf"));
                let live: Vec<usize> = (0..map.len())
                    .filter(|&s| map[s].as_u64() != Some(u64::from(u32::MAX)))
                    .collect();
                let (a, b) = (live[0], live[1]);
                assert_ne!(map[a], map[b]);
                map[b] = map[a].clone();
            },
        ),
        // A run of skipped slots past the most a run's count holds:
        // `0..usize::MAX` slots at the next try.
        (
            "sarima run",
            "sarima",
            sarima,
            r#"["y"]"#,
            r#"["x0"]"#,
            false,
            |v| {
                let buf = field(item(field(v, "est"), 0), "buf");
                items(field(buf, "w")).push(V::F64(f64::NAN));
                items(field(buf, "weight")).push(V::F64(-1e30));
                items(field(buf, "xw")).push(V::F64(f64::NAN));
            },
        ),
        // A run longer than `max_run - 1`, and one of no whole length.
        (
            "bocpd len",
            "bocpd",
            r#"{"type": "bocpd"}"#,
            "[]",
            r#"["x0", "x1"]"#,
            false,
            |v| {
                *field(item(field(v, "runs"), 1), "len") = V::F64(1e30);
            },
        ),
        (
            "bocpd part",
            "bocpd",
            r#"{"type": "bocpd"}"#,
            "[]",
            r#"["x0", "x1"]"#,
            false,
            |v| {
                *field(item(field(v, "runs"), 1), "len") = V::F64(0.5);
            },
        ),
        // A step held back that is below 0 or not a number: the next row's
        // decay by more than 1, or by the whole gap cap.
        (
            "clock pending",
            "ewridge",
            r#"{"type": "ewridge"}"#,
            r#"["y"]"#,
            r#"["x0"]"#,
            true,
            |v| {
                *field(field(field(v, "persisted"), "clock"), "pending") = V::F64(-1.0);
            },
        ),
        (
            "clock pending NaN",
            "ewridge",
            r#"{"type": "ewridge"}"#,
            r#"["y"]"#,
            r#"["x0"]"#,
            true,
            |v| {
                *field(field(field(v, "persisted"), "clock"), "pending") = V::F64(f64::NAN);
            },
        ),
        (
            "clock skipped",
            "ewridge",
            r#"{"type": "ewridge"}"#,
            r#"["y"]"#,
            r#"["x0"]"#,
            true,
            |v| {
                set(
                    field(field(v, "persisted"), "clock"),
                    "skipped_elapsed",
                    V::F64(-2.0),
                );
            },
        ),
        // The correlation stage's weight, its carried decay, a parameter
        // below 0, and a Q that is no number.
        ("dcc w", "dcc", dcc, r#"["y", "x0"]"#, "[]", true, |v| {
            *field(field(v, "stage"), "w") = V::F64(-1.0);
        }),
        (
            "dcc pending",
            "dcc",
            dcc,
            r#"["y", "x0"]"#,
            "[]",
            true,
            |v| {
                *field(field(v, "stage"), "pending") = V::F64(2.0);
            },
        ),
        ("dcc theta", "dcc", dcc, r#"["y", "x0"]"#, "[]", true, |v| {
            *item(field(field(v, "stage"), "theta"), 0) = V::F64(-0.5);
        }),
        ("dcc q", "dcc", dcc, r#"["y", "x0"]"#, "[]", true, |v| {
            *item(field(field(v, "stage"), "q"), 0) = V::F64(f64::NAN);
        }),
        // A count below 0 or of no whole rows (a stake past 1, and the
        // evidence a NaN), a log-wealth that is no number, a weight below 0.
        (
            "seqtest count",
            "seqtest",
            r#"{"type": "seqtest"}"#,
            r#"["y"]"#,
            "[]",
            false,
            |v| {
                *item(field(v, "n_pos"), 0) = V::F64(-0.6);
            },
        ),
        (
            "seqtest part",
            "seqtest",
            r#"{"type": "seqtest"}"#,
            r#"["y"]"#,
            "[]",
            false,
            |v| {
                *item(field(v, "n_neg"), 0) = V::F64(0.5);
            },
        ),
        (
            "seqtest wealth",
            "seqtest",
            r#"{"type": "seqtest"}"#,
            r#"["y"]"#,
            "[]",
            false,
            |v| {
                *item(field(v, "log_e_pos"), 0) = V::F64(f64::NAN);
            },
        ),
        (
            "seqtest weight",
            "seqtest",
            r#"{"type": "seqtest"}"#,
            r#"["y"]"#,
            "[]",
            false,
            |v| {
                *field(v, "w_sum") = V::F64(-1.0);
            },
        ),
        // A feature count whose intercept's one more overflows.
        (
            "kalman k",
            "kalman",
            kalman,
            r#"["y"]"#,
            r#"["x0", "x1"]"#,
            true,
            |v| {
                *field(field(v, "Kalman"), "n_features") = V::from(u64::MAX);
            },
        ),
        // A bins offset whose cells, one set per target, overflow.
        (
            "marginal off",
            "marginal",
            marginal,
            r#"["y", "cnt"]"#,
            r#"["x0", "x1"]"#,
            true,
            |v| {
                let off = items(field(field(v, "Marginal"), "off"));
                *off.last_mut().unwrap() = V::from(u64::MAX / 2 + 1);
            },
        ),
    ];
    let mut failed = Vec::new();
    for &(what, kind, model, targets, features, half_life, edit) in cases {
        let specs = vec![sweep_spec(kind, model, targets, features, half_life)];
        let mut bank = Bank::new(specs.clone()).unwrap_or_else(|e| panic!("{what}: {e}"));
        let _ = feed(&mut bank, &df, 2);
        let bytes = bank.save_bytes().unwrap();
        assert!(Bank::load_bytes(&bytes, Some(&specs)).is_ok(), "{what}");
        let mut v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
        edit(&mut v);
        let mut b = Vec::new();
        rmpv::encode::write_value(&mut b, &v).unwrap();
        let b = rheon_polars::reseal(&b);
        // Not stepped where it loads: a crafted run or slot map hangs the
        // row after it.
        let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Bank::load_bytes(&b, Some(&specs)).map(|_| ())
        }));
        match got {
            Ok(Err(e)) if e.contains("damaged") => {}
            Ok(Err(e)) => failed.push(format!("{what}: refused, but as {e}")),
            Ok(Ok(())) => failed.push(format!("{what}: loaded")),
            Err(_) => failed.push(format!("{what}: panicked")),
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Task 198 (D8): `weight_sum_settled` is a regular stream's ceiling, `w/(1 −
/// 2^(−d/h))` (docs/WARMUP-AND-CONVERGENCE.md §5.1), exactly from its second
/// row and null on its first, under a window and with no decay; and a
/// `min_weight` above that ceiling is named once it has withheld every row
/// for a half-life past 95% settled (row 76 of 80 here: `T = (i − 1)/2`,
/// 95% settled from `T = 30.5`), once, where one below it is not.
#[test]
fn weight_sum_settled_is_the_ceiling_and_an_unreachable_min_weight_is_named() {
    let n = 80usize;
    let (d, h, w) = (0.5, 7.0, 2.5);
    let df = df!(
        "t" => (0..n).map(|i| i as f64 * d).collect::<Vec<_>>(),
        "x0" => (0..n).map(|i| ((i * 7) % 11) as f64).collect::<Vec<_>>(),
        "y" => (0..n).map(|i| ((i * 3) % 13) as f64).collect::<Vec<_>>(),
        "w" => vec![w; n]
    )
    .unwrap();
    let spec = |model: &str, extra: &str| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": ["x0"],
                "clock": "t", "gap_cap": 5.0, "half_life": {h}, "weight": "w"{extra}}}"#
        ))
        .unwrap()
    };
    let settled = |bank: &Bank| -> Option<f64> {
        bank.summary(0, None)
            .unwrap()
            .column("weight_sum_settled")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
    };
    let ceiling = w / (1.0 - (-d / h).exp2());
    for rows in [1, 2, 5, 80] {
        let mut bank = Bank::new(vec![spec(r#"{"type": "rls"}"#, "")]).unwrap();
        bank.fit_predict(&df.slice(0, rows)).unwrap();
        match (rows, settled(&bank)) {
            (1, got) => assert_eq!(got, None, "one row has brought no clock"),
            (_, Some(got)) => assert!(
                (got - ceiling).abs() <= 1e-12 * ceiling,
                "{rows} rows: {got} against {ceiling}"
            ),
            (_, None) => panic!("{rows} rows: no estimate"),
        }
    }
    // Under a window, and with no decay, there is no ceiling to settle at.
    let no_decay: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0"],
            "clock": "t", "gap_cap": 5.0, "lam": 1.0, "weight": "w"}"#,
    )
    .unwrap();
    for s in [
        spec(r#"{"type": "ewridge", "window_size": 10.0}"#, ""),
        no_decay,
    ] {
        let mut bank = Bank::new(vec![s.clone()]).unwrap();
        bank.fit_predict(&df).unwrap();
        assert_eq!(settled(&bank), None, "{:?}", s.model);
    }
    let notices = |floor: f64| -> Vec<String> {
        let mut bank = Bank::new(vec![spec(
            r#"{"type": "rls"}"#,
            &format!(r#", "min_weight": {floor}"#),
        )])
        .unwrap();
        let mut all = Vec::new();
        for part in [df.slice(0, 40), df.slice(40, 40)] {
            bank.fit_predict(&part).unwrap();
            all.extend(bank.take_notices());
        }
        all
    };
    let unmet = notices(2.0 * ceiling);
    assert_eq!(unmet.len(), 1, "{unmet:?}");
    // It projects from the rows so far, which faster rows can outrun, so it
    // promises nothing for good (review round 5, F3).
    assert!(
        unmet[0].contains("has not been met")
            && unmet[0].contains("seen so far")
            && !unmet[0].contains("for good")
            && unmet[0].contains("Lower min_weight below"),
        "{unmet:?}"
    );
    // The ceiling to three figures, rounded down, so a floor below the
    // figure is below the ceiling too.
    let figure: f64 = unmet[0]
        .split("tops out near ")
        .nth(1)
        .and_then(|t| t.split(',').next())
        .and_then(|t| t.parse().ok())
        .expect("a figure");
    assert!(
        figure <= ceiling && figure > 0.99 * ceiling,
        "{figure} for {ceiling}"
    );
    assert!(notices(0.99 * ceiling).is_empty());
}

/// Task 208: a target no row has given a value with a positive weight reads
/// a weight of 0, and the ceiling's projection, `(0 − w₁(1 − s))/s`, made
/// that a negative ceiling, with advice to lower the floor below it ("tops
/// out near -0.0256"). Its notice says the target has had no such row, with
/// no figure: a target never present beside one that is. The present
/// target meets its floor and is not named. A stream whose every row weighs
/// 0 (which read "tops out near 0.0000") says nothing now: such rows count
/// in no clock (hard rule 9), so no wait passes.
#[test]
fn a_target_with_no_weighted_value_is_named_without_a_ceiling() {
    let n = 200usize;
    let df = df!(
        "x0" => (0..n).map(|i| ((i * 7) % 11) as f64).collect::<Vec<_>>(),
        "y" => (0..n).map(|i| ((i * 3) % 13) as f64).collect::<Vec<_>>(),
        "z" => vec![None::<f64>; n],
        "w" => vec![0.0; n]
    )
    .unwrap();
    for (targets, weight, named) in [
        (r#"["y", "z"]"#, "", "\"z\""),
        (r#"["y"]"#, r#", "weight": "w""#, "\"y\""),
    ] {
        let spec: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": {targets},
                "features": ["x0"], "half_life": 10.0, "min_weight": 5.0,
                "max_error_inflation": "inf"{weight}}}"#
        ))
        .unwrap();
        let mut bank = Bank::new(vec![spec]).unwrap();
        bank.fit_predict(&df).unwrap();
        let said = bank.take_notices();
        if !weight.is_empty() {
            assert!(said.is_empty(), "{said:?}");
            continue;
        }
        assert_eq!(said.len(), 1, "{said:?}");
        let msg = &said[0];
        assert!(
            msg.contains("min_weight = 5 has not been met for target")
                && msg.contains(named)
                && msg.contains(&format!(
                    "has learned no row with a value of target {named} and a positive weight"
                ))
                && !msg.contains("tops out")
                && !msg.contains("Lower min_weight"),
            "{msg}"
        );
        // The floor is the one number, beside the fixed "within 5%".
        let said = msg.replace("within 5% of", "");
        let digits: Vec<&str> = said
            .split(|c: char| !c.is_ascii_digit())
            .filter(|s| !s.is_empty())
            .collect();
        assert!(
            digits.iter().all(|d| *d == "5"),
            "the floor is the one number: {msg}"
        );
    }
}

/// Task 116 (G): a coefficient more ridge than data is named only on a row
/// the gates let through of a stream at least 95% settled, the rule the
/// other two notices keep. A duplicated pair under a ridge of 0.5 reads
/// `a / (2a + 0.5)`, below 0.5, from its first solve (at a ridge of 1e-8 it
/// reads 0.5 to rounding, on either side of it); at a half-life of 4 rows on a row clock the decay time before row
/// `i` is `i − 1`, so the stream is 95% settled from row 19, where
/// `1 − 2^(−18/4) = 0.956`, and row 18 reads 0.943. With no decay the
/// stream never settles and the warning never comes, while the field and the
/// summary say what it reads.
#[test]
fn the_support_notice_waits_for_a_settled_stream() {
    let n = 60usize;
    let x0: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let x1: Vec<f64> = (0..n).map(|i| ((i * 5) % 9) as f64 - 4.0).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| x0[i] - x1[i] + ((i * 3) % 7) as f64 * 0.1)
        .collect();
    let df = df!("x0" => &x0, "x1" => &x1, "x2" => &x0, "y" => &y).unwrap();
    let spec = |half_life: &str| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge", "ridge": 0.5}},
                "targets": ["y"], "features": ["x0", "x1", "x2"],
                "half_life": {half_life}, "coef_every": 1}}"#
        ))
        .unwrap()
    };
    let mut bank = Bank::new(vec![spec("4.0")]).unwrap();
    bank.fit_predict(&df.slice(0, 19)).unwrap();
    assert!(bank.take_notices().is_empty(), "not yet 95% settled");
    bank.fit_predict(&df.slice(19, 1)).unwrap();
    let got = bank.take_notices();
    assert!(
        got.len() == 1 && got[0].contains("support_coef is below 0.5"),
        "{got:?}"
    );
    bank.fit_predict(&df.slice(20, 40)).unwrap();
    assert!(bank.take_notices().is_empty(), "once per instance");

    let mut flat = Bank::new(vec![spec(r#""inf""#)]).unwrap();
    flat.fit_predict(&df).unwrap();
    assert!(flat.take_notices().is_empty(), "no decay, never settled");
    let min = flat
        .summary(0, None)
        .unwrap()
        .column("support_coef_min")
        .unwrap()
        .f64()
        .unwrap()
        .get(0)
        .unwrap();
    assert!(min < 0.5, "{min}");
}

/// PLAN 857: crossed brackets, `[L, U]`-covering brackets, both-null brackets,
/// and rows whose column limits cross teach `tobit` nothing and must neither
/// increment `summary().rows_learned` nor advance `learned_clock` /
/// `last_learned` (direct or under `embargo` + `drain`), while leaving
/// `describe()` (raw `lower_bound`/`upper_bound` stats) and `weight_sum`
/// untouched.
#[test]
fn bracket_rows_that_teach_nothing_do_not_count_as_learned() {
    // 10 rows with limits L = 0.0, U = 10.0 on clock t = 1..=10:
    //  0 (t=1):  [2.0, 4.0]      -> Between  (learnable)
    //  1 (t=2):  [5.0, 3.0]      -> Crossed  (no-op)
    //  2 (t=3):  [-1.0, 11.0]    -> covers [L, U] -> Null (no-op)
    //  3 (t=4):  [None, 12.0]    -> covers [L, U] -> Null (no-op)
    //  4 (t=5):  [-2.0, None]    -> covers [L, U] -> Null (no-op)
    //  5 (t=6):  [None, None]    -> Null     (no-op)
    //  6 (t=7):  [3.0, 3.0]      -> Point    (learnable)
    //  7 (t=8):  [None, 4.0]     -> Below    (learnable)
    //  8 (t=9):  [6.0, None]     -> Above    (learnable)
    //  9 (t=10): [8.0, 2.0]      -> Crossed  (no-op)
    let df = df!(
        "t" => (1..=10).map(|i| i as f64).collect::<Vec<_>>(),
        "x0" => (0..10).map(|i| i as f64 * 0.25).collect::<Vec<_>>(),
        "lo" => vec![
            Some(2.0), Some(5.0), Some(-1.0), None, Some(-2.0),
            None, Some(3.0), None, Some(6.0), Some(8.0),
        ],
        "hi" => vec![
            Some(4.0), Some(3.0), Some(11.0), Some(12.0), None,
            None, Some(3.0), Some(4.0), None, Some(2.0),
        ],
        "yp" => vec![
            None, Some(1.0), None, None, None,
            None, None, None, None, None,
        ],
        "L" => vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
        "U" => vec![10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 5.0],
    )
    .unwrap();

    // Case 1: Fixed limits [0, 10], bracket-only target.
    let spec: Spec = serde_json::from_str(
        r#"{
            "name": "m",
            "model": {"type": "tobit", "left": 0.0, "right": 10.0},
            "targets": [{"name": "y", "lower_bound": "lo", "upper_bound": "hi"}],
            "features": ["x0"],
            "clock": "t",
            "gap_cap": 100.0,
            "half_life": "inf",
            "emit_clocks": true
        }"#,
    )
    .unwrap();
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    let out = bank.fit_predict(&df).unwrap();
    let sum = bank.summary(0, None).unwrap();
    assert_eq!(
        sum.column("rows_fed").unwrap().i64().unwrap().get(0),
        Some(10)
    );
    assert_eq!(
        sum.column("rows_processed").unwrap().i64().unwrap().get(0),
        Some(10)
    );
    // Only rows 0, 6, 7, 8 teach the model.
    assert_eq!(
        sum.column("rows_learned").unwrap().i64().unwrap().get(0),
        Some(4)
    );
    // weight_sum still counts all 10 accepted rows (library convention).
    assert_eq!(
        sum.column("weight_sum").unwrap().f64().unwrap().get(0),
        Some(10.0)
    );

    // `learned_clock` before each row: None before row 0; 1.0 across no-op rows
    // 1..=6 (never advances on rows 1..=5!); then 7.0 at row 7, 8.0 at row 8,
    // 9.0 at row 9 (does not advance to 10.0 on crossed row 9).
    let m_struct = out[0].struct_().unwrap();
    let lc: Vec<Option<f64>> = m_struct
        .field_by_name("learned_clock")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .collect();
    assert_eq!(
        lc,
        vec![
            None,
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(7.0),
            Some(8.0),
            Some(9.0),
        ]
    );

    // `describe()` still carries raw `lo` (7 non-null) and `hi` (7 non-null) stats.
    let desc = bank.describe(0, None).unwrap();
    let cols = desc.column("column").unwrap().str().unwrap();
    let counts = desc.column("count").unwrap().i64().unwrap();
    let roles_col = desc
        .column("role")
        .unwrap()
        .cast(&DataType::String)
        .unwrap();
    let roles = roles_col.str().unwrap();
    let mut seen = std::collections::HashMap::new();
    for i in 0..desc.height() {
        seen.insert(
            cols.get(i).unwrap().to_string(),
            (roles.get(i).unwrap().to_string(), counts.get(i).unwrap()),
        );
    }
    assert_eq!(seen["lo"], ("lower_bound".to_string(), 7));
    assert_eq!(seen["hi"], ("upper_bound".to_string(), 7));
    assert_eq!(seen["y"], ("target".to_string(), 1)); // only [3.0, 3.0] is a point

    // Case 2: Mixed plain + bracket target: row 1 has crossed bracket but usable
    // plain target `yp = 1.0`, so rows_learned becomes 5 (rows 0, 1, 6, 7, 8).
    let mixed: Spec = serde_json::from_str(
        r#"{
            "name": "m",
            "model": {"type": "tobit", "left": 0.0, "right": 10.0},
            "targets": ["yp", {"name": "y", "lower_bound": "lo", "upper_bound": "hi"}],
            "features": ["x0"],
            "clock": "t",
            "gap_cap": 100.0,
            "half_life": "inf"
        }"#,
    )
    .unwrap();
    let mut bank_mix = Bank::new(vec![mixed]).unwrap();
    bank_mix.fit_predict(&df).unwrap();
    assert_eq!(
        bank_mix
            .summary(0, None)
            .unwrap()
            .column("rows_learned")
            .unwrap()
            .i64()
            .unwrap()
            .get(0),
        Some(5)
    );

    // Case 3: Column limits where row 9 has crossed limits `L = U = 5.0` and
    // row 9 has a valid bracket `[2.0, 4.0]` -> still excluded!
    let df_col = df
        .clone()
        .lazy()
        .with_columns([
            when(col("t").eq(lit(10.0)))
                .then(lit(2.0))
                .otherwise(col("lo"))
                .alias("lo"),
            when(col("t").eq(lit(10.0)))
                .then(lit(4.0))
                .otherwise(col("hi"))
                .alias("hi"),
        ])
        .collect()
        .unwrap();
    let col_spec: Spec = serde_json::from_str(
        r#"{
            "name": "m",
            "model": {"type": "tobit", "left_column": "L", "right_column": "U"},
            "targets": [{"name": "y", "lower_bound": "lo", "upper_bound": "hi"}],
            "features": ["x0"],
            "clock": "t",
            "gap_cap": 100.0,
            "half_life": "inf"
        }"#,
    )
    .unwrap();
    let mut bank_col = Bank::new(vec![col_spec]).unwrap();
    bank_col.fit_predict(&df_col).unwrap();
    assert_eq!(
        bank_col
            .summary(0, None)
            .unwrap()
            .column("rows_learned")
            .unwrap()
            .i64()
            .unwrap()
            .get(0),
        Some(4)
    );

    // Case 4: Embargo = 2 + drain: delayed no-op rows (1..=5 and 9) never
    // advance `learned_clock` / `last_learned` on release or during `drain`.
    let emb_spec: Spec = serde_json::from_str(
        r#"{
            "name": "m",
            "model": {"type": "tobit", "left": 0.0, "right": 10.0},
            "targets": [{"name": "y", "lower_bound": "lo", "upper_bound": "hi"}],
            "features": ["x0"],
            "clock": "t",
            "gap_cap": 100.0,
            "half_life": "inf",
            "embargo": 2.0,
            "emit_clocks": true
        }"#,
    )
    .unwrap();
    let mut bank_emb = Bank::new(vec![emb_spec]).unwrap();
    let out_emb = bank_emb.fit_predict(&df).unwrap();
    let lc_emb: Vec<Option<f64>> = out_emb[0]
        .struct_()
        .unwrap()
        .field_by_name("learned_clock")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .collect();
    // Row 0 (t=1) released at t=3 (row 2) -> learned_clock becomes 1.0 at row 2.
    // Rows 1..=5 released at t=4..8 -> all no-ops -> stays 1.0 through row 7.
    // Row 6 (t=7) released at t=9 (row 8) -> learned_clock becomes 7.0 at row 8.
    // Row 7 (t=8) released at t=10 (row 9) -> learned_clock becomes 8.0 at row 9.
    assert_eq!(
        lc_emb,
        vec![
            None,
            None,
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(7.0),
            Some(8.0),
        ]
    );
    // Drain releases row 8 (t=9, learnable) and row 9 (t=10, crossed no-op).
    // Next predicted row must read `learned_clock == 9.0`, NOT `10.0`!
    assert_eq!(bank_emb.drain_to(ClockValue::F64(100.0)).unwrap(), 2);
    let probe = df!(
        "t" => vec![11.0],
        "x0" => vec![0.0],
        "lo" => vec![Some(2.0)],
        "hi" => vec![Some(4.0)],
    )
    .unwrap();
    let pred = bank_emb.predict(&probe).unwrap();
    let lc_after_drain = pred[0]
        .struct_()
        .unwrap()
        .field_by_name("learned_clock")
        .unwrap()
        .f64()
        .unwrap()
        .get(0);
    assert_eq!(lc_after_drain, Some(9.0));
}
