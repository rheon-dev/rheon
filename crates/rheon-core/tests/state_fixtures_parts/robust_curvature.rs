//! What the `*_curvature*` cases freeze (schema 78, PLAN 1088 and 1089): the
//! default ridge's own scales, and the rows that enter a quantile fit's Gram.

use super::*;

fn decoded(f: &Fixture) -> rmpv::Value {
    rmpv::decode::read_value(&mut &f.bytes()[..]).unwrap()
}

/// Each of them has the flag, on a relative ridge with its scales; no other
/// fixture does, nor any kept one, and those go on without it.
#[test]
fn the_curvature_fixtures_alone_have_the_flag() {
    if regenerating() {
        return;
    }
    let flag = ["model", "Robust", "ridge_by_curvature"];
    let mut with = Vec::new();
    for f in frozen::ALL {
        let v = decoded(f);
        if at(&v, &flag).is_some() {
            assert_eq!(at(&v, &flag).unwrap().as_bool(), Some(true), "{}", f.name);
            let relative = at(&v, &["model", "Robust", "ridge_relative"]).unwrap();
            assert_eq!(relative.as_bool(), Some(true), "{}", f.name);
            assert!(held(at(&v, &["model", "Robust", "spread"]).unwrap()) > 0);
            with.push(f.name);
        }
    }
    with.sort_unstable();
    assert_eq!(
        with,
        [
            "huber_curvature_line",
            "huber_curvature_sets",
            "huber_curvature_tukey",
            "quantile_curvature",
            "quantile_curvature_line",
            "quantile_curvature_origin",
            "quantile_curvature_refit",
            "quantile_curvature_refit_done",
        ]
    );
    for (schema, set) in previous_sets() {
        for f in set {
            assert!(at(&decoded(f), &flag).is_none(), "v{schema}/{}", f.name);
        }
    }
}

/// Every one holds the size its fits resolve a residual to, a target, and the
/// two whose targets lie on a line hold one above 0: at the save, and on through
/// the continuation.
#[test]
fn the_line_fixtures_hold_a_resolution() {
    if regenerating() {
        return;
    }
    let sizes = |bytes: &[u8]| {
        let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let list = at(&v, &["model", "Robust", "resolution"])?.as_array()?;
        Some(list.iter().map(|r| r.as_f64().unwrap()).collect::<Vec<_>>())
    };
    for f in frozen::ALL.iter().filter(|f| f.name.contains("_curvature")) {
        let of = sizes(&f.bytes()).unwrap();
        assert!(of.len() == 2 && of.iter().all(|r| *r >= 0.0), "{}", f.name);
        if !f.name.ends_with("_line") {
            continue;
        }
        let mut m = load(&case_of(f), &f.bytes()).unwrap();
        let mut held = of;
        for row in f.rows() {
            assert!(
                held.iter().all(|r| 0.0 < *r && *r < 1e-9),
                "{}: {held:?}",
                f.name
            );
            m.step(&row);
            held = sizes(&named(&m.state())).unwrap();
        }
    }
    for (schema, set) in previous_sets() {
        for f in set {
            assert_eq!(sizes(&f.bytes()), None, "v{schema}/{}", f.name);
        }
    }
}

/// A row outside the band enters the Gram in the continuation: the band's
/// weight only decays, and the Gram's falls by less.
#[test]
fn a_row_enters_by_its_own_step_in_the_continuation() {
    if regenerating() {
        return;
    }
    for name in ["quantile_curvature", "quantile_curvature_origin"] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let mut m = load(&case_of(f), &f.bytes()).unwrap();
        let weights = |bytes: &[u8]| {
            let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
            let of = |key| {
                let list = at(&v, &["model", "Robust", key]).unwrap().as_array();
                let all = list.unwrap().iter().map(|w| w.as_f64().unwrap());
                all.collect::<Vec<_>>()
            };
            (of("wj"), of("wband"))
        };
        let (mut before, mut entered) = (weights(&f.bytes()), 0);
        for row in f.rows() {
            m.step(&row);
            let after = weights(&named(&m.state()));
            for j in 0..after.0.len() {
                let kept = |a: &[f64], b: &[f64]| a[j] / b[j];
                let (gram, band) = (kept(&after.0, &before.0), kept(&after.1, &before.1));
                let aged = 0.5f64.powf(row.d / 200.0);
                let outside = (band - aged).abs() < 1e-12;
                entered += usize::from(outside && gram > aged * (1.0 + 1e-10));
            }
            before = after;
        }
        assert!(entered > 0, "{name}: no row entered by its step");
    }
}

/// The refits fall in the continuations of the cases saved before one, and
/// behind the save of the others.
#[test]
fn the_refits_are_reached_or_done() {
    if regenerating() {
        return;
    }
    let done = |bytes: &[u8]| {
        let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let list = at(&v, &["model", "Robust", "refit"]).unwrap().as_array();
        let all = list.unwrap().iter();
        all.map(|b| at(b, &["done"]).unwrap().as_bool().unwrap())
            .collect::<Vec<_>>()
    };
    for (name, was) in [
        ("quantile_curvature_refit", false),
        ("quantile_curvature_refit_done", true),
        ("huber_curvature_sets", false),
        ("huber_curvature_tukey", true),
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        assert_eq!(done(&f.bytes()), [was; 2], "{name}");
        let mut m = load(&case_of(f), &f.bytes()).unwrap();
        for row in f.rows() {
            m.step(&row);
        }
        assert_eq!(done(&named(&m.state())), [true; 2], "{name}");
    }
}
