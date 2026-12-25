//! The started `sarima` files whose stream no longer starts by the row they
//! were saved on (PLAN 1133), out of `state_fixtures.rs` to keep it under
//! the repository's size limit.
//!
//! Their two features have means and neither is a constant, so the start
//! waits for the level they carry and is still buffering at the save, where
//! a build of schema 75 had opened. The files freeze a started run's layout,
//! which a longer stream or another `max_se` would change along with the
//! schema's kept files that convert to them. So the current files are what
//! this build saves of schema 75's.

use super::*;

const STARTED: [&str; 2] = ["sarima_estimated", "sarima_decayed_started"];

/// [`cases::saved`], with [`STARTED`] loaded from schema 75's files.
pub(crate) fn saved(case: &Case) -> (Box<dyn cases::Run>, Vec<cases::Row>) {
    if !STARTED.contains(&case.name) {
        return cases::saved(case);
    }
    let (_, set) = previous_sets()
        .into_iter()
        .find(|(schema, _)| *schema == 75)
        .expect("schema 75's set");
    let f = set.iter().find(|f| f.name == case.name).unwrap();
    let m = load(case, &f.bytes()).unwrap_or_else(|e| panic!("{}: {e}", case.name));
    (m, case.rows())
}

/// The stream itself is still waiting at the save, on the rows it holds; a
/// case here that starts again by then goes back to its stream. A state
/// schema 75 saved while its start waited is held to the rule too: loaded,
/// and fed the rows to that save, it waits as the stream does, where the
/// kept file of that row has started.
#[test]
fn the_kept_starts_are_of_streams_that_now_wait() {
    if regenerating() {
        return;
    }
    let run = |m: &dyn cases::Run| {
        let v = rmpv::decode::read_value(&mut named(&m.state()).as_slice()).unwrap();
        let est = at(&v, &["model", "Sarima", "est", "0"]).unwrap().clone();
        let started = at(&est, &["run", "x"]).is_some();
        let held = at(&est, &["buf", "w"]).and_then(rmpv::Value::as_array);
        (started, held.map_or(0, Vec::len))
    };
    let (_, set) = previous_sets()
        .into_iter()
        .find(|(schema, _)| *schema == 75)
        .unwrap();
    for (started, waiting) in [
        ("sarima_estimated", "sarima_buffering"),
        ("sarima_decayed_started", "sarima_decayed_buffering"),
    ] {
        let cases = all();
        let case = |name: &str| cases.iter().find(|c| c.name == name).unwrap();
        let (to, from) = (case(started), case(waiting));
        let (stream, rows) = cases::saved(to);
        let (is, held) = run(&*stream);
        assert!(!is && held > 100, "{started}: {is} {held}");
        assert!(run(&*saved(to).0).0, "{started}");
        let f = set.iter().find(|f| f.name == waiting).unwrap();
        let mut m = load(from, &f.bytes()).unwrap();
        for r in &rows[from.before..to.before] {
            m.step(r);
        }
        assert_eq!(run(&*m), (is, held), "{waiting}");
    }
}
