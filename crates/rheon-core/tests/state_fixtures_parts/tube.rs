//! The forms the young rows of a tube's spread are saved in (PLAN 985, schema
//! 78).

use super::*;

/// Each target's pairs, the sum of its rows' squared weights and the decay
/// since the first; `None` where the state writes none.
type Young = (Vec<(f64, f64)>, f64, f64);

fn young(name: &str) -> Option<Vec<Young>> {
    let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let held = at(&v, &["model", f.variant, "young_spread"])?;
    let num = |v: &rmpv::Value, key: &str| at(v, &[key]).and_then(rmpv::Value::as_f64).unwrap();
    let of = |t: &rmpv::Value| {
        let rows = at(t, &["rows"]).and_then(rmpv::Value::as_array).unwrap();
        let pair = |p: &rmpv::Value| {
            let p = p.as_array().unwrap();
            (p[0].as_f64().unwrap(), p[1].as_f64().unwrap())
        };
        (rows.iter().map(pair).collect(), num(t, "q"), num(t, "left"))
    };
    Some(held.as_array().unwrap().iter().map(of).collect())
}

/// Part way through its first rows a target holds a pair a row; past the
/// cap the most it may, some of them merged, so the pairs' squared weights
/// add up to more than the rows' do; a target with none beside one that
/// joined late; and nothing at all once every spread is known.
#[test]
fn the_young_rows_of_a_tube_are_written() {
    if regenerating() {
        return;
    }
    let squares = |t: &Young| t.0.iter().map(|p| p.1 * p.1).sum::<f64>();
    let part = young("pa_tube_young").expect("rows");
    assert!(part.iter().all(|t| t.0.len() > 3 && t.0.len() < 24));
    assert!(part.iter().all(|t| (squares(t) / t.1 - 1.0).abs() < 1e-12));
    let merged = young("pa_tube_merged").expect("rows");
    assert!(merged.iter().all(|t| t.0.len() == 24), "{merged:?}");
    assert!(merged.iter().all(|t| squares(t) > 1.01 * t.1), "{merged:?}");
    for t in part.iter().chain(&merged) {
        assert!(t.0.windows(2).all(|p| p[0].0 <= p[1].0), "in order");
        assert!(t.2 > 0.0 && t.2 < 1.0, "{}", t.2);
    }
    let joined = young("sgd_tube_joined").expect("rows");
    assert!(
        joined[0].0.is_empty() && joined[1].0.len() > 3,
        "{joined:?}"
    );
    assert!(young("sgd_start_tube").is_some());
    for name in ["sgd_tube_known", "sgd_start", "sgd_spread"] {
        assert!(young(name).is_none(), "{name}");
    }
}
