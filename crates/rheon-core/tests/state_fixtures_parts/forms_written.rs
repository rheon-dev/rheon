//! Two forms tests moved unchanged out of `state_fixtures.rs` to keep it under the
//! repository's size limit: the span clock's forms and `sgd`'s target-spread forms.

use super::*;

/// The one span clock's forms (review 584, M22-4): a place handed stamps
/// writes the last one (`last`), on a temporal clock, a number clock and
/// the row clock; a place never handed one writes none. Its keys on the row
/// clock are the handed stamps, so no state writes a count of the rows that
/// counted or a row-clock flag beside its window's keys.
#[test]
fn the_span_clock_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    for (name, path) in [
        (
            "expectile_clock_window",
            &["model", "Expectile", "clock", "place", "last"][..],
        ),
        (
            "realized_clock_window",
            &["model", "Realized", "window", "place", "last"][..],
        ),
        (
            "power_variation_clock_window",
            &["model", "PowerVariation", "window", "place", "last"][..],
        ),
        (
            "dependence_window_clock",
            &["model", "Dependence", "place", "last"][..],
        ),
    ] {
        assert!(at(&decoded(name), path).is_some(), "{name}: {path:?}");
    }
    for (name, path) in [
        (
            "isotonic_clock",
            &["model", "Isotonic", "clock", "place"][..],
        ),
        ("ddsketch_clock", &["model", "DdSketch", "clock"][..]),
        ("krls_clock", &["model", "Krls", "clock"][..]),
        (
            "corrchange_window_clock",
            &["model", "CorrChange", "clock"][..],
        ),
    ] {
        let d = decoded(name);
        let place = at(&d, path).unwrap_or_else(|| panic!("{name}: {path:?}"));
        assert!(at(place, &["own"]).is_some(), "{name}: the summed clock");
        for key in ["last", "counted", "on_rows", "read"] {
            assert!(
                at(place, &[key]).is_none(),
                "{name}: {key} in an unstamped place"
            );
        }
    }
}

/// `sgd`'s target-spread forms (schema 64, docs/PLAN.md task 278: D1, D2,
/// D8, D-S): `sgd_spread`, `sgd_unstable`, `sgd_resting` and
/// `sgd_spread_adagrad` keep each target's spread under the squared loss and
/// its level, every one holding a number, and the cases without the flag
/// write none. A state of this build writes, in the place the unstable
/// rate's gate kept its sums, the rules it is fitted under (review 584,
/// M6-1): every `sgd` case here, the gate being a kept set's alone. A
/// settled level writes `done` (M6-6): `sgd_unstable` at a constant rate of
/// 2, whose gain passed the mean's once the mean was known, `sgd_resting` at
/// 0.01 once its weight passed 100, and `sgd_spread_adagrad`, whose level
/// waits on the mean's precision alone.
/// `sgd_unstable` is capped and predicts every row after its save.
#[test]
fn the_target_spread_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let field = |name: &str, key: &str| -> rmpv::Value {
        at(&decoded(name), &["model", "Sgd", key])
            .cloned()
            .unwrap_or_else(|| panic!("{name}: no {key}"))
    };
    let len = |v: &rmpv::Value| v.as_array().map_or(0, Vec::len);
    for name in [
        "sgd_spread",
        "sgd_unstable",
        "sgd_spread_adagrad",
        "sgd_resting",
    ] {
        let on = at(&decoded(name), &["model", "Sgd", "cfg", "target_spread"])
            .and_then(rmpv::Value::as_bool);
        assert_eq!(on, Some(true), "{name}: cfg.target_spread");
        for key in ["spread", "level"] {
            assert_eq!(len(&field(name, key)), 2, "{name}: {key}, one a target");
            assert!(held(&field(name, key)) > 0, "{name}: {key} holds nothing");
        }
        // Settled where the rate's gain has passed the mean's: at a
        // constant 2, at 0.01 over 300 rows, and under AdaGrad (the mean's
        // precision alone); not under `inv_scaling` from 0.05 by row 40.
        let settled = matches!(name, "sgd_unstable" | "sgd_spread_adagrad" | "sgd_resting");
        for lv in field(name, "level").as_array().unwrap() {
            let done = at(lv, &["done"]).and_then(rmpv::Value::as_bool);
            assert_eq!(done, settled.then_some(true), "{name}: level {lv}");
        }
    }
    // The rules a state of this build is fitted under, in a field of their
    // own and not in the gate's place; the gate's sums only in a state saved
    // before them (the kept sets).
    for f in frozen::ALL.iter().filter(|f| f.variant == "Sgd") {
        let d = decoded(f.name);
        let rules = at(&d, &["model", "Sgd", "rules"]).and_then(rmpv::Value::as_u64);
        assert_eq!(rules, Some(1), "{}: the rules field", f.name);
        assert!(
            at(&d, &["model", "Sgd", "gain"]).is_none(),
            "{}: no gate's sums",
            f.name
        );
    }
    for name in ["sgd", "sgd_huber", "sgd_logistic"] {
        assert_eq!(
            len(&field(name, "level")),
            0,
            "{name}: level without the flag"
        );
    }
    for name in ["sgd_spread", "sgd_unstable", "sgd_resting"] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let mut m = load(&case_of(f), &f.bytes()).unwrap();
        let preds: Vec<f64> = f.rows().iter().flat_map(|r| m.step(r).pred).collect();
        assert!(preds.iter().all(|p| p.is_finite()), "{name}: {preds:?}");
    }
}
