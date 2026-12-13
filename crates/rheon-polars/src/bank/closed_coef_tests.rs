//! A closed row's `coef` is the coefficients of the targets its Gram was
//! fitted from, in the Gram's order: under `target_gaps = "own_rows"` the
//! ones present on the group's rows.
use crate::{Bank, Spec};
use polars::prelude::*;

fn spec() -> Spec {
    serde_json::from_str(
        r#"{"name": "closes", "model": {"type": "ewridge", "ridge": [0.1, 1.0]},
            "targets": ["y0", "y1"], "features": ["x0", "x1"],
            "half_life": 50.0, "coef_every": 1, "group": "g",
            "group_close": "monotone"}"#,
    )
    .unwrap()
}

/// The rows of group `g`: `y0` null where `skip0`, `y1` null where `skip1`.
fn rows(g: i64, n: usize, skip0: bool, skip1: bool) -> DataFrame {
    let x0: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let x1: Vec<f64> = (0..n).map(|i| ((i * 5) % 9) as f64 - 4.0).collect();
    let y0: Vec<Option<f64>> = (0..n)
        .map(|i| (!skip0).then(|| 2.0 * x0[i] - x1[i] + 0.1 * (i % 3) as f64))
        .collect();
    let y1: Vec<Option<f64>> = (0..n)
        .map(|i| (!skip1).then(|| -3.0 * x0[i] + 0.5 * x1[i] + 0.2 * (i % 4) as f64))
        .collect();
    df!("g" => vec![g; n], "x0" => &x0, "x1" => &x1, "y0" => &y0, "y1" => &y1).unwrap()
}

type Closed = Vec<(String, Vec<String>, Vec<Option<f64>>)>;

/// A bank's closed rows: group, targets and coefficients.
fn closed(bank: &mut Bank) -> Closed {
    let f = bank.closed_groups(None, true).unwrap();
    let col = |name: &str| f.column(name).unwrap().as_materialized_series().clone();
    let (group, targets, coef) = (col("group"), col("targets"), col("coef"));
    let strings = |s: Series| -> Vec<String> {
        s.str()
            .unwrap()
            .iter()
            .map(|v| v.unwrap().to_string())
            .collect()
    };
    (0..f.height())
        .map(|i| {
            let t = targets.list().unwrap().get_as_series(i).unwrap();
            // A Gram no solve has run on has no fit: `coef` is null.
            let c = coef.list().unwrap().get_as_series(i);
            (
                strings(group.clone())[i].clone(),
                strings(t),
                c.map_or_else(Vec::new, |c| c.f64().unwrap().iter().collect()),
            )
        })
        .collect()
}

fn one_target(name: &str) -> Spec {
    let mut s = spec();
    s.targets = vec![name.to_string()].into();
    s
}

fn feed(bank: &mut Bank, skips: [(i64, bool, bool); 5], n: [usize; 5]) {
    for ((g, s0, s1), n) in skips.into_iter().zip(n) {
        bank.fit_predict(&rows(g, n, s0, s1)).unwrap();
    }
}

/// Two targets under `own_rows`: a group's Grams are the target sets its
/// rows have, each with the coefficients of its targets, the `k + 1` of each
/// in a run in the Gram's order. A group with only `y0` has one Gram of
/// `[y0]` carrying that target's slice and one of `[y1]` whose slice is
/// null; a group with both has `[y0, y1]` and both slices; a group with
/// neither, a Gram that never solved and no `coef`. Each fit is the
/// single-target bank's on the same rows, which does not slice anything.
#[test]
fn a_closed_rows_coefficients_are_its_gram_targets_slices() {
    let skips = [
        (1, false, true),
        (2, true, false),
        (3, true, true),
        (4, false, false),
        (5, false, false),
    ];
    let n = [40, 40, 40, 40, 2];
    let mut both = Bank::new(vec![spec()]).unwrap();
    feed(&mut both, skips, n);
    let got = closed(&mut both);
    let mut y0 = Bank::new(vec![one_target("y0")]).unwrap();
    feed(&mut y0, skips.map(|(g, a, _)| (g, a, true)), n);
    let mut y1 = Bank::new(vec![one_target("y1")]).unwrap();
    feed(&mut y1, skips.map(|(g, _, b)| (g, true, b)), n);
    let (r0, r1) = (closed(&mut y0), closed(&mut y1));
    let ref_of = |r: &Closed, g: &str| {
        r.iter()
            .find(|(k, _, c)| k == g && c.iter().all(Option::is_some))
            .map(|r| r.2.clone())
    };
    let find = |g: &str, t: &[&str]| {
        got.iter()
            .find(|(k, ts, _)| k == g && ts.iter().map(String::as_str).eq(t.iter().copied()))
            .unwrap_or_else(|| panic!("no row {g} {t:?} in {got:?}"))
            .2
            .clone()
    };
    let close = |a: &[Option<f64>], b: &[Option<f64>]| {
        assert_eq!(a.len(), b.len(), "{a:?} {b:?}");
        for (x, y) in a.iter().zip(b) {
            match (x, y) {
                (Some(x), Some(y)) => {
                    assert!((x - y).abs() <= 1e-12 * y.abs().max(1.0), "{a:?} {b:?}")
                }
                (x, y) => assert_eq!(x, y),
            }
        }
    };
    let c0 = ref_of(&r0, "1").unwrap();
    assert_eq!(c0.len(), 6);
    close(&find("1", &["y0"]), &c0);
    assert_eq!(find("1", &["y1"]), vec![None; 6]);
    let c1 = ref_of(&r1, "2").unwrap();
    close(&find("2", &["y1"]), &c1);
    assert_eq!(find("2", &["y0"]), vec![None; 6]);
    // No row of group 3 carries a target, so its Gram never reaches the
    // first solve's floor of a row per coefficient: no fit.
    assert_eq!(find("3", &["y0", "y1"]), Vec::<Option<f64>>::new());
    let mut want = ref_of(&r0, "4").unwrap();
    want.extend(ref_of(&r1, "4").unwrap());
    close(&find("4", &["y0", "y1"]), &want);
}
