//! The refit's saved forms, part full and done (schema 64, PLAN 277 and
//! 278): moved out of `state_fixtures.rs` whole when it reached its size cap.

use super::*;

/// The refit's forms (schema 64, docs/PLAN.md task 277): `huber_refit` and
/// `sgd_huber_refit` are saved with every target's buffer part full -- rows
/// held, fewer learned than the configuration's count -- and their
/// continuations fill them, so the refit runs on a row the fixture holds;
/// `huber_refit_done` and `sgd_huber_refit_done` are saved after it, every
/// buffer done and empty. `quantile_refit` and `quantile_refit_done` are
/// the quantile refit's same two forms (task 278, D-Q2). The cases with the
/// refit off write no buffer.
#[test]
fn the_refit_is_written_part_full_and_done() {
    if regenerating() {
        return;
    }
    let buffers = |bytes: &[u8], variant: &str| -> (u64, Vec<(bool, u64, usize)>) {
        let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let cap = at(&v, &["model", variant, "cfg", "refit_rows"])
            .and_then(rmpv::Value::as_u64)
            .unwrap_or_else(|| panic!("{variant}: cfg.refit_rows"));
        let list = at(&v, &["model", variant, "refit"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{variant}: refit"))
            .iter()
            .map(|b| {
                let done = at(b, &["done"]).and_then(rmpv::Value::as_bool).unwrap();
                let learned = at(b, &["learned"]).and_then(rmpv::Value::as_u64).unwrap();
                (done, learned, held(at(b, &["rows"]).unwrap()))
            })
            .collect();
        (cap, list)
    };
    for (name, variant) in [
        ("huber_refit", "Robust"),
        ("sgd_huber_refit", "Sgd"),
        ("quantile_refit", "Robust"),
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let (cap, list) = buffers(&f.bytes(), variant);
        assert_eq!(list.len(), 2, "{name}: a buffer a target");
        for (done, learned, rows) in &list {
            assert!(
                !done && *learned > 0 && *learned < cap && *rows > 0,
                "{name}: {list:?}"
            );
        }
        let mut m = load(&case_of(f), &f.bytes()).unwrap();
        for row in f.rows() {
            m.step(&row);
        }
        let (_, after) = buffers(&named(&m.state()), variant);
        assert!(
            after.iter().all(|(done, _, rows)| *done && *rows == 0),
            "{name}: the continuation does not reach the refit: {after:?}"
        );
    }
    for (name, variant) in [
        ("huber_refit_done", "Robust"),
        ("sgd_huber_refit_done", "Sgd"),
        ("quantile_refit_done", "Robust"),
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let (cap, list) = buffers(&f.bytes(), variant);
        assert_eq!(list.len(), 2, "{name}: a buffer a target");
        for (done, learned, rows) in &list {
            assert!(*done && *learned == cap && *rows == 0, "{name}: {list:?}");
        }
    }
    for (name, variant) in [
        ("huber", "Robust"),
        ("sgd_huber", "Sgd"),
        ("quantile", "Robust"),
        ("quantile_mad", "Robust"),
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        assert_eq!(buffers(&f.bytes(), variant), (0, vec![]), "{name}");
    }
}
