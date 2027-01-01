//! `bank_outliers`: a bank under `outlier_threshold`, saved with every form
//! its ranges take (schema 77). Both parts at two half-lives, the features
//! alone, the target alone, ranges that age by the row, and the scores of a
//! grid's slots; groups of which one has a single row; a feature that is an indicator, one that never
//! moves, and one that is wild now and then; a wild target; a null target;
//! and labels that come late and out of order. Its `huber` is pinned to the
//! default ridge of schema 77, which a kept file goes on with; the default
//! since is `bank_curvature`'s.

use super::*;
use rmpv::Value;

const ROWS: usize = 160;
/// The rows before the save: group `b`'s only one is the last of them.
const FIRST: usize = 121;

const SPECS: [&str; 6] = [
    r#"{"name": "both", "model": {"type": "ewridge"}, "targets": ["y", "z"], "features": ["x", "flag", "same"], "half_life": [20.0, 60.0], "group": "g", "weight": "w", "outlier_threshold": 5.0}"#,
    r#"{"name": "late", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"], "clock": "t", "label_clock": "known", "half_life": 40.0, "gap_cap": 9.0, "group": "g", "weight": "w", "outlier_threshold": 3.0}"#,
    r#"{"name": "bounded", "model": {"type": "huber"}, "targets": ["y"], "features": ["x"], "half_life": 40.0, "group": "g", "weight": "w", "outlier_threshold": 5.0, "pinned": {"ridge": {"relative": 1e-6}}}"#,
    r#"{"name": "level", "model": {"type": "holt"}, "targets": ["y"], "features": [], "half_life": 40.0, "group": "g", "weight": "w", "outlier_threshold": 4.0}"#,
    r#"{"name": "rows", "model": {"type": "expectile", "expectile": 0.6, "window_rows": 40}, "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 9.0, "half_life": "inf", "group": "g", "weight": "w", "outlier_threshold": 5.0, "outlier_features": false}"#,
    r#"{"name": "grid", "model": {"type": "ewridge", "ridge": [0.001, 1000.0]}, "targets": ["y", "z"], "features": ["x"], "half_life": 40.0, "group": "g", "weight": "w", "outlier_threshold": 5.0}"#,
];

fn specs() -> Vec<Spec> {
    SPECS
        .iter()
        .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
        .collect()
}

fn frame() -> DataFrame {
    let mut r = lcg(976);
    let (mut t, mut known, mut g) = (vec![], vec![], vec![]);
    let (mut x, mut flag, mut y, mut z, mut w) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..ROWS {
        let clock = 0.5 * i as f64;
        t.push(clock);
        known.push(clock + 0.5 * (1 + (i * 7) % 5) as f64);
        g.push(if i == FIRST - 1 || i % 40 == 39 && i > FIRST {
            "b"
        } else {
            "a"
        });
        let (a, noise) = (r(), 0.1 * r());
        x.push(if i % 47 == 40 { 1e4 } else { a });
        flag.push(if i % 25 == 7 { 1.0 } else { 0.0 });
        let v = 2.0 * a + noise;
        y.push((i % 19 != 3).then_some(if i % 53 == 45 { v + 1e5 } else { v }));
        z.push(-a + 0.2 * r());
        w.push(if i % 23 == 9 { 0.0 } else { 1.0 + 0.25 * r() });
    }
    df!("t" => t, "known" => known, "g" => g, "x" => x, "flag" => flag,
        "same" => vec![4.0; ROWS], "y" => y, "z" => z, "w" => w)
    .unwrap()
}

pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = Bank::new(specs()).unwrap();
    bank.fit_predict(&df.slice(0, FIRST)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(FIRST as i64, ROWS - FIRST),
    )
}

pub(crate) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(), bytes, input)
}

/// Every map under `v` that `key` names.
fn under<'a>(v: &'a Value, key: &str, out: &mut Vec<&'a Value>) {
    match v {
        Value::Map(m) => {
            for (k, x) in m {
                if k.as_str() == Some(key) {
                    out.push(x);
                }
                under(x, key, out);
            }
        }
        Value::Array(a) => a.iter().for_each(|x| under(x, key, out)),
        _ => {}
    }
}

fn get<'a>(v: &'a Value, key: &str) -> &'a Value {
    let Value::Map(m) = v else {
        panic!("{key} of {v}")
    };
    &m.iter()
        .find(|(k, _)| k.as_str() == Some(key))
        .unwrap_or_else(|| panic!("no {key} in {v}"))
        .1
}

fn num(v: &Value, key: &str) -> f64 {
    get(v, key).as_f64().unwrap()
}

/// The fixture holds each form of the ranges: with and without a scale, a
/// column one value holds most of, a list of either kind and none, and
/// counts of rows for both parts and of none.
#[test]
fn the_outlier_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_outliers")
        .expect("the fixture");
    let state = rmpv::decode::read_value(&mut &unhex(f.state)[..]).unwrap();
    let mut found = Vec::new();
    under(&state, "outliers", &mut found);
    let ranges: Vec<&Value> = found.iter().flat_map(|v| v.as_array().unwrap()).collect();
    // Two groups: two instances of one spec, and one of each of the others.
    assert_eq!(ranges.len(), 2 * 7);
    let list = |r: &Value, key: &str| get(r, key).as_array().unwrap().clone();
    // A feature with the weight it shares, and whether one value holds most.
    let features: Vec<(f64, bool, Value)> = ranges
        .iter()
        .flat_map(|r| {
            let all = get(r, "features");
            let w = num(all, "weight");
            list(all, "columns")
                .into_iter()
                .map(move |c| (w, num(&c, "majority_net") > 0.5 * w, c))
        })
        .collect();
    let targets: Vec<Value> = ranges.iter().flat_map(|r| list(r, "targets")).collect();
    let feature = |has: &dyn Fn(f64, bool, f64) -> bool| {
        features
            .iter()
            .any(|(w, still, c)| has(*w, *still, num(c, "variance")))
    };
    let target = |has: &dyn Fn(f64, f64) -> bool| {
        targets
            .iter()
            .any(|t| has(num(t, "weight"), num(t, "scale_sq")))
    };
    let count = |part: &str, has: &dyn Fn(f64, f64) -> bool| {
        ranges.iter().any(|r| {
            let c = get(r, part);
            has(num(c, "rows"), num(c, "weight"))
        })
    };
    let none = |r: &Value| list(get(r, "features"), "columns").is_empty();
    let score = |has: &dyn Fn(f64, f64) -> bool| {
        ranges
            .iter()
            .flat_map(|r| list(r, "scores"))
            .any(|s| has(num(&s, "mean_sq"), num(&s, "weight")))
    };
    let has: [(&str, bool); 14] = [
        ("a slot of a score", score(&|m, w| m > 0.0 && w > 0.0)),
        ("a slot with no residual yet", score(&|_, w| w == 0.0)),
        (
            "one prediction a target",
            ranges
                .iter()
                .any(|r| list(r, "scores").is_empty() && !list(r, "targets").is_empty()),
        ),
        (
            "a feature of a scale",
            feature(&|_, still, v| v > 0.0 && !still),
        ),
        ("an indicator", feature(&|_, still, v| v > 0.0 && still)),
        (
            "a feature of one value",
            feature(&|w, _, v| v == 0.0 && w > 2.0),
        ),
        (
            "a feature of one row",
            feature(&|w, _, v| v == 0.0 && w > 0.0 && w < 2.0),
        ),
        ("a target of a scale", target(&|_, s| s > 0.0)),
        ("a target with no residual yet", target(&|w, _| w == 0.0)),
        ("no features", ranges.iter().any(|r| none(r))),
        (
            "no targets",
            ranges.iter().any(|r| list(r, "targets").is_empty()),
        ),
        (
            "rows by a feature",
            count("by_feature", &|n, w| n > 0.0 && w > 0.0),
        ),
        (
            "rows by a target",
            count("by_target", &|n, w| n > 0.0 && w > 0.0),
        ),
        (
            "no rows by a target",
            count("by_target", &|n, w| n == 0.0 && w == 0.0),
        ),
    ];
    for (form, there) in has {
        assert!(there, "the fixture holds no range with {form}");
    }
}
