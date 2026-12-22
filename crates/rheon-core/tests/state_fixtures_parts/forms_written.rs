//! Three forms tests moved unchanged out of `state_fixtures.rs` to keep it under the
//! repository's size limit: the span clock's forms, `sgd`'s target-spread forms, and
//! the anchored sketch forms.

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

/// The anchored MAD sketches' forms (schema 64, task 278, the user's
/// 2026-10-26; schema 65, task 323). `huber_mad_anchored`,
/// `sgd_huber_mad_anchored`, `marginal_bins_huber_anchored`, `quantile_mad`
/// and `huber_mad_awaiting` set the flag with the refit off, every sketch
/// on the grid fixed at 1; `quantile_refit` is saved while its refit
/// waits, its sketches untouched on the grid, and `quantile_refit_done`
/// after it, anchored at the converged residuals' median. The cases
/// without the flag write it `false` and keep no anchor, the form a state
/// saved before schema 64 goes on in. A sketch a state of 64 or earlier
/// held is marked to keep anchoring at its first value:
/// `huber_mad_awaiting_first_value` writes that mark on every sketch,
/// saved awaiting, and `huber_refit_first_value` on every sketch, saved
/// mid-buffer, anchored at its first residual; no other case writes it.
#[test]
fn the_anchored_sketch_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let robust = ["model", "Robust"];
    let sgd = ["model", "Sgd"];
    let bins = ["model", "Marginal", "bins", "hist", "scales"];
    let robust_cfg = ["model", "Robust", "cfg"];
    let sgd_cfg = ["model", "Sgd", "cfg"];
    let bins_cfg = ["model", "Marginal", "cfg", "bins"];
    #[derive(Clone, Copy, Debug)]
    enum Anchors {
        None,
        Grid,
        Set,
        Awaiting,
    }
    // (case, where its sketches are, where its flag is, whether it is set,
    // its anchors)
    type Form<'a> = (&'a str, &'a [&'a str], &'a [&'a str], bool, Anchors);
    let cases: [Form; 13] = [
        (
            "huber_mad_anchored",
            &robust,
            &robust_cfg,
            true,
            Anchors::Grid,
        ),
        (
            "huber_mad_awaiting_first_value",
            &robust,
            &robust_cfg,
            true,
            Anchors::Awaiting,
        ),
        (
            "huber_refit_first_value",
            &robust,
            &robust_cfg,
            true,
            Anchors::Set,
        ),
        ("quantile_mad", &robust, &robust_cfg, true, Anchors::Grid),
        ("quantile_refit", &robust, &robust_cfg, true, Anchors::Grid),
        (
            "quantile_refit_done",
            &robust,
            &robust_cfg,
            true,
            Anchors::Set,
        ),
        (
            "huber_mad_awaiting",
            &robust,
            &robust_cfg,
            true,
            Anchors::Grid,
        ),
        (
            "sgd_huber_mad_anchored",
            &sgd,
            &sgd_cfg,
            true,
            Anchors::Grid,
        ),
        (
            "marginal_bins_huber_anchored",
            &bins,
            &bins_cfg,
            true,
            Anchors::Grid,
        ),
        (
            "marginal_bins_refit_done",
            &bins,
            &bins_cfg,
            true,
            Anchors::Set,
        ),
        ("huber_mad", &robust, &robust_cfg, false, Anchors::None),
        ("sgd_huber_mad", &sgd, &sgd_cfg, false, Anchors::None),
        (
            "marginal_bins_huber",
            &bins,
            &bins_cfg,
            false,
            Anchors::None,
        ),
    ];
    // The histogram a state of 64 builds at its freeze anchors each sketch
    // at its first deviation, marked so; `marginal_bins_refit_first_value_frozen`
    // is saved past that freeze, its mark `before_65` cleared there (schema
    // 67) and its two sketches marked.
    let marked_cases = [
        "huber_mad_awaiting_first_value",
        "huber_refit_first_value",
        "marginal_bins_refit_first_value_frozen",
    ];
    for (name, place, flag_at, flag, anchors) in cases {
        let v = decoded(name);
        let path: Vec<&str> = flag_at.iter().copied().chain(["mad_anchor"]).collect();
        let got = at(&v, &path).and_then(rmpv::Value::as_bool);
        assert_eq!(got, Some(flag), "{name}: cfg.mad_anchor");
        let is_q = name.starts_with("quantile");
        let key = if is_q { "iqr" } else { "mad" };
        let path: Vec<&str> = place.iter().copied().chain([key]).collect();
        let sketches = at(&v, &path)
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: no sketches"));
        assert_eq!(sketches.len(), 2, "{name}: a sketch a target");
        for q in sketches {
            if is_q {
                let an = at(q, &["neg", "anchor"]).and_then(rmpv::Value::as_f64);
                let ap = at(q, &["pos", "anchor"]).and_then(rmpv::Value::as_f64);
                for a in [an, ap] {
                    match anchors {
                        Anchors::None => assert_eq!(a, None, "{name}: an anchor without the flag"),
                        Anchors::Grid => assert_eq!(a, Some(1.0), "{name}: the grid fixed at 1"),
                        Anchors::Set => assert!(
                            a.is_some_and(|a| a > 0.0 && a != 1.0),
                            "{name}: anchor {a:?}"
                        ),
                        Anchors::Awaiting => assert_eq!(a, Some(0.0), "{name}: awaiting"),
                    }
                }
            } else {
                let mark = at(q, &["anchor_by_first_value"]).and_then(rmpv::Value::as_bool);
                assert_eq!(
                    mark,
                    marked_cases.contains(&name).then_some(true),
                    "{name}: anchor_by_first_value"
                );
                let a = at(q, &["anchor"]).and_then(rmpv::Value::as_f64);
                match anchors {
                    Anchors::None => assert_eq!(a, None, "{name}: an anchor without the flag"),
                    Anchors::Grid => assert_eq!(a, Some(1.0), "{name}: the grid fixed at 1"),
                    Anchors::Set => assert!(
                        a.is_some_and(|a| a > 0.0 && a != 1.0),
                        "{name}: anchor {a:?}"
                    ),
                    Anchors::Awaiting => assert_eq!(a, Some(0.0), "{name}: awaiting"),
                }
            }
        }
    }
    // While a refit waits its buffers hold each row's `|e|`, a finite
    // number at least 0 or -1 where the scale took none, and the sketch
    // holds nothing; a state of 64 read by this build holds none, its
    // sketch fed.
    for (name, place, keeps) in [
        ("huber_refit", &robust, true),
        ("quantile_refit", &robust, true),
        ("sgd_huber_refit", &sgd, true),
        ("huber_refit_first_value", &robust, false),
    ] {
        let v = decoded(name);
        let path: Vec<&str> = place.iter().copied().chain(["refit"]).collect();
        let bufs = at(&v, &path).and_then(rmpv::Value::as_array).unwrap();
        assert_eq!(bufs.len(), 2, "{name}: a buffer a target");
        for b in bufs {
            let rows = at(b, &["rows"]).and_then(rmpv::Value::as_array).unwrap();
            let learned = at(b, &["learned"]).and_then(rmpv::Value::as_u64).unwrap();
            assert!(!rows.is_empty() && learned > 0, "{name}: an open buffer");
            let resid = at(b, &["resid"]).unwrap();
            if keeps {
                let e = resid.as_array().unwrap();
                assert_eq!(e.len() as u64, learned, "{name}: an |e| a row");
                assert!(
                    e.iter().filter_map(rmpv::Value::as_f64).any(|e| e > 0.0),
                    "{name}: {e:?}"
                );
            } else {
                assert!(resid.is_nil(), "{name}: {resid:?}");
            }
        }
        let is_q = name.starts_with("quantile");
        let key = if is_q { "iqr" } else { "mad" };
        let path: Vec<&str> = place.iter().copied().chain([key]).collect();
        let fed = at(&v, &path)
            .and_then(rmpv::Value::as_array)
            .unwrap()
            .iter()
            .any(|q| {
                if is_q {
                    at(q, &["neg", "buckets"])
                        .and_then(rmpv::Value::as_array)
                        .is_some_and(|b| !b.is_empty())
                        || at(q, &["pos", "buckets"])
                            .and_then(rmpv::Value::as_array)
                            .is_some_and(|b| !b.is_empty())
                } else {
                    at(q, &["buckets"])
                        .and_then(rmpv::Value::as_array)
                        .is_some_and(|b| !b.is_empty())
                }
            });
        assert_eq!(fed, !keeps, "{name}: the sketch fed");
    }
    // A histogram whose refit waits holds each row's deviations from each
    // target's location; one a state of 64 left inside its warm-up builds
    // its histogram by that build's rule, and says so.
    let v = decoded("marginal_bins_refit");
    let held = at(&v, &["model", "Marginal", "bins", "hist", "scales", "held"]).unwrap();
    let e = at(held, &["e"]).and_then(rmpv::Value::as_array).unwrap();
    let w = at(held, &["w"]).and_then(rmpv::Value::as_array).unwrap();
    assert!(!w.is_empty() && e.len() == 2 * w.len(), "{held:?}");
    assert!(e.iter().filter_map(rmpv::Value::as_f64).any(|e| e > 0.0));
    let v = decoded("marginal_bins_refit_first_value");
    let b = at(&v, &["model", "Marginal", "bins"]).unwrap();
    assert!(at(b, &["hist"]).is_some_and(rmpv::Value::is_nil));
    assert_eq!(
        at(b, &["before_65"]).and_then(rmpv::Value::as_bool),
        Some(true)
    );
    assert!(
        at(b, &["held"])
            .and_then(rmpv::Value::as_array)
            .is_some_and(|h| !h.is_empty())
    );
    // Past its freeze the mark is cleared (schema 67, task 340): the
    // histogram is built, the refit's rows are held on, and the field is
    // not written. (The schema-66 build's file of the same case, marked
    // past its freeze, went with the unreleased sets in task 791.)
    let v = decoded("marginal_bins_refit_first_value_frozen");
    let b = at(&v, &["model", "Marginal", "bins"]).unwrap();
    assert!(at(b, &["hist"]).is_some_and(|h| !h.is_nil()));
    assert!(at(b, &["before_65"]).is_none(), "cleared at the freeze");
    assert!(
        at(b, &["held"])
            .and_then(rmpv::Value::as_array)
            .is_some_and(|h| !h.is_empty()),
        "saved before its refit"
    );
    for f in frozen::ALL {
        if f.name != "marginal_bins_refit_first_value" {
            let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
            assert_eq!(sketches(&v, "before_65"), 0, "{}", f.name);
        }
    }
    // No other fixture writes the mark.
    for f in frozen::ALL {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let marked = sketches(&v, "anchor_by_first_value");
        let want = if marked_cases.contains(&f.name) { 2 } else { 0 };
        assert_eq!(marked, want, "{}: marked sketches", f.name);
    }
}
