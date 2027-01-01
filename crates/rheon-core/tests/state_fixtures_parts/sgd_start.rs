//! The forms `sgd`'s young level under a sign-valued loss is saved in (PLAN
//! 985, schema 78).

use super::*;

/// The pairs each target holds, `None` where the state writes none.
fn pairs(name: &str) -> Option<Vec<Vec<(f64, f64)>>> {
    let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let start = at(&v, &["model", "Sgd", "start"])?;
    let num = |v: &rmpv::Value, i: usize| v.as_array().unwrap()[i].as_f64().unwrap();
    let of = |t: &rmpv::Value| {
        let rows = t.as_array().unwrap().iter();
        rows.map(|p| (num(p, 0), num(p, 1))).collect()
    };
    Some(start.as_array().unwrap().iter().map(of).collect())
}

/// Each target's level: its weight, and whether it has settled.
fn levels(name: &str) -> Vec<(f64, bool)> {
    let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let levels = at(&v, &["model", "Sgd", "level"]).unwrap().as_array();
    let of = |l: &rmpv::Value| {
        let w = at(l, &["w"]).and_then(rmpv::Value::as_f64).unwrap();
        let done = at(l, &["done"]).and_then(rmpv::Value::as_bool);
        (w, done.unwrap_or(false))
    };
    levels.unwrap().iter().map(of).collect()
}

/// Part way through the start a state holds a pair a learned row, the two
/// targets a different count of them; past the cap it holds the most a target
/// may, the merged rows' weight in the pairs that stay; and before the first
/// row it holds none and writes none, as a state from before the field.
#[test]
fn the_young_levels_rows_are_written() {
    if regenerating() {
        return;
    }
    let part = pairs("sgd_start").expect("sgd_start holds rows");
    assert_eq!(part.len(), 2);
    assert!(
        part[0].len() > part[1].len() && part[1].len() > 3,
        "{part:?}"
    );
    let merged = pairs("sgd_start_merged").expect("sgd_start_merged holds rows");
    assert!(merged.iter().all(|t| t.len() == 24), "at the cap");
    let held = [
        "sgd_start",
        "sgd_start_tube",
        "sgd_start_merged",
        "sgd_start_cut",
    ];
    for name in held {
        let held = pairs(name).expect("rows");
        for (t, (w, done)) in held.iter().zip(levels(name)) {
            assert!(!done && !t.is_empty(), "{name}");
            assert!(t.windows(2).all(|p| p[0].0 <= p[1].0), "{name}: in order");
            let sum: f64 = t.iter().map(|p| p.1).sum();
            assert!((sum / w - 1.0).abs() < 1e-12, "{name}: {sum} of {w}");
        }
    }
    assert!(pairs("sgd_start_awaited").is_none());
    assert_eq!(levels("sgd_start_awaited"), [(0.0, false); 2]);
    // Under the cut of `inf` a level part way through its mean holds no row.
    assert!(pairs("sgd_start_mean").is_none());
    assert!(
        levels("sgd_start_mean")
            .iter()
            .all(|&(w, done)| w > 0.0 && !done)
    );
    // The cut is written where it is not the default, and only there.
    let cut = |name: &str| {
        let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        at(&v, &["model", "Sgd", "cfg", "start_outlier_threshold"]).and_then(rmpv::Value::as_f64)
    };
    assert_eq!(cut("sgd_start_cut"), Some(4.0));
    assert_eq!(cut("sgd_start_mean"), Some(f64::INFINITY));
    for name in ["sgd_start", "sgd_start_tube", "sgd_start_awaited", "sgd"] {
        assert_eq!(cut(name), None, "{name}");
    }
    // `sgd_eps` is every kept set's, whose builds took the mean; and the cut
    // is written, at its default, beside a later field that is not at its own.
    assert_eq!(cut("sgd_eps"), Some(f64::INFINITY));
    assert_eq!(cut("sgd_tube_threshold"), Some(2.0));
    // A state with no young level's rows, whatever its loss, writes no field.
    for name in ["sgd", "sgd_spread", "sgd_eps", "sgd_variants"] {
        assert!(pairs(name).is_none(), "{name}");
    }
}
