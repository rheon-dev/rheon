//! The forms of censored regression's layout (PLAN 812), each frozen
//! non-empty by some fixture: the start before its first try, buffering
//! with a fit taken, committed and gone; held `not_identified`,
//! `not_converged` and at its room with rows dropped; sliding at its room
//! with its oldest rows frozen into sums; across a gap with rows that find
//! no factor; the sums `G̃`, `h` and `nₑ` and the gate's; Kish's squares and
//! the weights' own size. Kept apart from `state_fixtures.rs` to hold that file under
//! the repository's source-size cap.

use super::*;

fn decoded(name: &str) -> rmpv::Value {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no fixture {name}"));
    rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
}

fn model<'a>(v: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    at(v, &["model", "Tobit", key]).filter(|x| !x.is_nil())
}

fn start<'a>(v: &'a rmpv::Value, j: usize, key: &str) -> Option<&'a rmpv::Value> {
    at(model(v, "start")?, &[&j.to_string(), key]).filter(|x| !x.is_nil())
}

fn flag(v: Option<&rmpv::Value>) -> bool {
    v.and_then(rmpv::Value::as_bool).unwrap_or(false)
}

fn count(v: Option<&rmpv::Value>) -> u64 {
    v.and_then(rmpv::Value::as_u64).unwrap_or(0)
}

fn wait(v: &rmpv::Value) -> String {
    start(v, 0, "wait")
        .and_then(rmpv::Value::as_str)
        .unwrap_or("warm")
        .to_owned()
}

#[test]
fn the_tobit_forms_are_written() {
    if regenerating() {
        return;
    }
    // (name, started, done, wait)
    let forms = [
        ("tobit", true, true, "warm"),
        ("tobit_first_rows", false, false, "warm"),
        ("tobit_buffering", true, false, "warm"),
        ("tobit_columns", true, false, "warm"),
        ("tobit_not_identified", false, false, "not_identified"),
        ("tobit_not_converged", false, false, "not_converged"),
        ("tobit_above_room", false, false, "not_converged"),
        ("tobit_sliding", true, false, "warm"),
        ("tobit_gap", true, false, "warm"),
        ("tobit_brackets", true, false, "warm"),
        ("tobit_far", true, true, "warm"),
        ("tobit_far_sliding", true, false, "warm"),
    ];
    for (name, started, done, waits) in forms {
        let v = decoded(name);
        let psi = model(&v, "psi").expect("psi");
        assert_eq!(held(psi) > 0, started, "{name}: the fit");
        assert_eq!(held(model(&v, "gram").unwrap()) > 0, started, "{name}: G̃");
        assert_eq!(held(model(&v, "score").unwrap()) > 0, started, "{name}: h");
        let ne = model(&v, "exact")
            .and_then(|e| at(e, &["0"]))
            .and_then(rmpv::Value::as_f64);
        assert_eq!(ne.is_some_and(|n| n > 0.0), started, "{name}: nₑ");
        for gate in ["exact_w", "exact_w2", "w2"] {
            let g = model(&v, gate)
                .and_then(|e| at(e, &["0"]))
                .and_then(rmpv::Value::as_f64);
            assert!(
                g.is_some_and(|g| g > 0.0) || !started,
                "{name}: the gate's {gate}"
            );
        }
        assert_eq!(flag(start(&v, 0, "done")), done, "{name}: committed");
        assert_eq!(wait(&v), waits, "{name}: the wait");
        let rows = start(&v, 0, "rows").map_or(0, held);
        assert_eq!(rows > 0, !done, "{name}: the buffer");
        assert!(count(start(&v, 0, "learned")) > 0, "{name}: rows learned");
        assert!(held(model(&v, "w_target").unwrap()) > 0, "{name}: weights");
        assert!(
            held(model(&v, "kinds").unwrap()) > 0,
            "{name}: rows by kind"
        );
        // The harness's uneven weights from its third row: every case past
        // it writes its own size.
        assert_eq!(
            model(&v, "own_size").is_some_and(|o| held(o) > 0),
            name != "tobit_first_rows",
            "{name}: the weights' own size"
        );
        assert_eq!(
            model(&v, "kish").is_some(),
            name == "tobit_columns",
            "{name}: Kish"
        );
    }
    // A try taken and counted, its share kept, and its running buffer decay written.
    let b = decoded("tobit_buffering");
    assert!(count(start(&b, 0, "tried")) > 0);
    assert!(start(&b, 0, "kept").is_some());
    assert!(start(&b, 0, "decay").is_some());
    // Committed with the passes of the fit it committed.
    let c = decoded("tobit");
    assert!(count(start(&c, 0, "passes")) > 0);
    // At the room with no fit: rows dropped.
    let a = decoded("tobit_above_room");
    assert!(count(start(&a, 0, "dropped")) > 0);
    assert!(flag(start(&a, 0, "at_room")) || count(start(&a, 0, "dropped")) > 0);
    // Sliding: rows frozen into the sums of the fit's information and score.
    let s = decoded("tobit_sliding");
    assert!(flag(start(&s, 0, "at_room")), "sliding: at its room");
    assert!(count(start(&s, 0, "frozen")) > 0, "sliding: rows frozen");
    assert!(start(&s, 0, "frozen_gram").is_some_and(|g| held(g) > 0));
    assert!(start(&s, 0, "frozen_score").is_some_and(|g| held(g) > 0));
    assert!(start(&s, 0, "frozen_w").is_some_and(|g| held(g) > 0));
    assert!(start(&s, 0, "frozen_exact").is_some_and(|g| held(g) > 0));
    // Far from 0: each target its own levels, the committed fit's line, and
    // the frozen sums about them; near 0 no level.
    for name in ["tobit_far", "tobit_far_sliding"] {
        let f = decoded(name);
        for j in ["0", "1"] {
            let own = at(model(&f, "about").expect("references"), &[j]).unwrap();
            assert!(at(own, &["x"]).is_some_and(|x| held(x) > 0), "{name}: ρ_x");
            let t = at(own, &["t"]).and_then(rmpv::Value::as_f64);
            assert!(t.is_some_and(|t| t > 1e6), "{name}: ρ_t {t:?}");
            // The second target, twice the first's slopes on the same noise.
            if name == "tobit_far" && j == "1" {
                assert!(
                    at(own, &["line"]).is_some_and(|b| held(b) == 2),
                    "{name}: b"
                );
            }
        }
    }
    let fs = decoded("tobit_far_sliding");
    assert!(count(start(&fs, 0, "frozen")) > 0, "far: rows frozen");
    for name in ["tobit_first_rows", "tobit_buffering", "tobit_sliding"] {
        assert!(model(&decoded(name), "about").is_none(), "{name}: near 0");
    }
    // A bracket: its target's rows of every kind but crossed, and the
    // buffer's rows a second end wide, a bracket's kind among them.
    let br = decoded("tobit_brackets");
    let kinds = at(model(&br, "kinds").unwrap(), &["1"]).unwrap();
    for (k, what) in ["exact", "lower limit", "between ends"].iter().enumerate() {
        let i = [0, 1, 3][k];
        assert!(
            at(kinds, &[&i.to_string()]).and_then(rmpv::Value::as_u64) > Some(0),
            "brackets: rows {what}"
        );
    }
    assert!(
        at(model(&br, "cfg").unwrap(), &["brackets", "1"]).and_then(rmpv::Value::as_bool)
            == Some(true),
        "brackets: the second target's"
    );
    let rows = start(&br, 1, "rows").expect("the bracket's buffer");
    let width = 2 + 4;
    let flat: Vec<f64> = match rows {
        rmpv::Value::Array(a) => a.iter().filter_map(rmpv::Value::as_f64).collect(),
        _ => Vec::new(),
    };
    assert!(
        flat.len().is_multiple_of(width) && !flat.is_empty(),
        "brackets: row width"
    );
    assert!(
        flat.chunks_exact(width).any(|r| r[width - 2] == 2.0),
        "brackets: a bracket's row buffered"
    );
    // Across a gap of sixty half-lives: rows with no factor of the sums.
    let g = decoded("tobit_gap");
    assert!(
        count(model(&g, "solve_failures")) > 0,
        "gap: solve failures"
    );
}
