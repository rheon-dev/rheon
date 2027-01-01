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

/// Every state of a tube holds the last value of each target that has learned
/// a row, with the weight of its rows that repeat where any does, which is
/// most of the weight where most do; and an empty place for a target with no
/// row yet. No state of another loss holds any.
#[test]
fn the_repeats_of_a_tubes_target_are_written() {
    if regenerating() {
        return;
    }
    let state = |name: &str| {
        let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let of = |name: &str| -> Option<Vec<Vec<f64>>> {
        let variant = if name.starts_with("pa") { "Pa" } else { "Sgd" };
        let held = at(&state(name), &["model", variant, "repeats"]).cloned()?;
        let numbers = |t: &rmpv::Value| {
            let t = t.as_array().unwrap().iter();
            t.map(|v| v.as_f64().unwrap()).collect()
        };
        Some(held.as_array().unwrap().iter().map(numbers).collect())
    };
    for name in [
        "pa_tube_young",
        "pa_tube_merged",
        "sgd_tube_known",
        "sgd_tube_joined",
    ] {
        let t = of(name).expect(name);
        assert!(t.iter().all(|t| t.len() == 1), "{name}: {t:?}");
    }
    let t = of("pa_tube_repeats").unwrap();
    assert_eq!(t.iter().map(Vec::len).collect::<Vec<_>>(), [2, 2, 0]);
    let held = at(&state("pa_tube_repeats"), &["model", "Pa", "spread"]).cloned();
    for (t, spread) in t.iter().zip(held.unwrap().as_array().unwrap()).take(2) {
        let memory = at(spread, &["w_sum"]).unwrap().as_f64().unwrap();
        assert!(t[1] > 0.5 * memory && t[1] < memory, "{t:?} {memory}");
    }
    assert!(of("sgd_spread").is_none() && of("sgd_start").is_none());
}

/// A state says `eps_outlier_threshold` where it is not the default and only
/// there; at a wider one it holds its first rows and its repeats as at the
/// default, and at `inf` neither.
#[test]
fn a_tubes_threshold_is_written_where_it_is_not_the_default() {
    if regenerating() {
        return;
    }
    for (name, variant, threshold, holds) in [
        ("pa_tube_young", "Pa", None, true),
        ("sgd_start_tube", "Sgd", None, true),
        ("pa_tube_threshold", "Pa", Some(12.0), true),
        ("sgd_tube_threshold", "Sgd", Some(12.0), true),
        ("pa_tube_unheld", "Pa", Some(f64::INFINITY), false),
        ("sgd_tube_unheld", "Sgd", Some(f64::INFINITY), false),
        ("pa", "Pa", Some(f64::INFINITY), false),
        ("sgd_eps", "Sgd", Some(f64::INFINITY), false),
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let says = at(&v, &["model", variant, "cfg", "eps_outlier_threshold"]);
        assert_eq!(says.and_then(rmpv::Value::as_f64), threshold, "{name}");
        for field in ["young_spread", "repeats"] {
            let held = at(&v, &["model", variant, field]).is_some();
            assert_eq!(held, holds, "{name}: {field}");
        }
    }
}

/// Every map under `v` that holds the spread of a tube's targets: the model's
/// own, or its wrapper's template and members.
fn tubes<'a>(v: &'a rmpv::Value, out: &mut Vec<&'a rmpv::Value>) {
    match v {
        rmpv::Value::Map(fields) => {
            let eps = at(v, &["cfg", "eps"]).is_some()
                || at(v, &["cfg", "loss", "epsilon_insensitive"]).is_some();
            if eps && at(v, &["spread"]).is_some() {
                out.push(v);
            }
            fields.iter().for_each(|(_, x)| tubes(x, out));
        }
        rmpv::Value::Array(items) => items.iter().for_each(|x| tubes(x, out)),
        _ => {}
    }
}

/// A state saved before schema 78 held no far target and says nothing of
/// `eps_outlier_threshold`. It goes on so: every kept state of a tube, and of
/// a wrapper's members that draw one, says `inf` when it is saved again and
/// never holds a first row or a repeat. It gives its own frozen rows, but for
/// one saved before schema 76, which 2.4.0 already read under the rows' mean
/// weight ([`own_size_788`] bounds its move).
#[test]
fn a_kept_tube_goes_on_with_no_target_held() {
    if regenerating() {
        return;
    }
    let mut seen = std::collections::BTreeSet::new();
    for (schema, set) in frozen::PREVIOUS_SETS {
        for f in set.iter().filter(|_| *schema < 78) {
            let what = format!("v{schema}/{}", f.name);
            let kept = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
            let mut held = Vec::new();
            tubes(&kept, &mut held);
            if held.is_empty() {
                continue;
            }
            seen.insert((*schema, f.name));
            let says = |v: &rmpv::Value| at(v, &["cfg", "eps_outlier_threshold"]).cloned();
            assert!(held.iter().all(|t| says(t).is_none()), "{what}");
            let mut m = load(&case_of(f), &f.bytes()).unwrap_or_else(|e| panic!("{what}: {e}"));
            let tol = if f.writer == writer() { 0.0 } else { TOL };
            let unheld = |m: &dyn cases::Run, when: &str| {
                let saved = named(&m.state());
                let saved = rmpv::decode::read_value(&mut saved.as_slice()).unwrap();
                let mut now = Vec::new();
                tubes(&saved, &mut now);
                assert_eq!(now.len(), held.len(), "{what}, {when}");
                for t in now {
                    let threshold = says(t).and_then(|t| t.as_f64());
                    assert_eq!(threshold, Some(f64::INFINITY), "{what}, {when}");
                    for name in ["young_spread", "repeats"] {
                        assert!(at(t, &[name]).is_none(), "{what}, {when}: {name}");
                    }
                }
            };
            unheld(&*m, "loaded");
            for (i, (row, want)) in f.rows().iter().zip(f.outs()).enumerate() {
                let got = m.step(row);
                if !own_size_788::kept(*schema, f.name) {
                    same_out(&format!("{what}, row {i}"), &got, &want, tol);
                }
            }
            unheld(&*m, "after its rows");
        }
    }
    for (schema, names) in [
        (61, &["pa", "pa_warming", "sgd_eps"][..]),
        (
            77,
            &["pa_average", "pa_kish", "online_bagging_regressor_kish"][..],
        ),
    ] {
        for name in names {
            assert!(
                seen.contains(&(schema, *name)),
                "v{schema}/{name}: {seen:?}"
            );
        }
    }
}
