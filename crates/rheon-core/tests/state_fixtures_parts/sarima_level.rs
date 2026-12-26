//! The started `sarima` files whose stream starts at another row than
//! theirs did (PLAN 1133), out of `state_fixtures.rs` to keep it under
//! the repository's size limit.
//!
//! Their start is held to another rule than schema 75's build held it to, so
//! the stream itself opens at another try, on another count of rows. The
//! files freeze a started run's layout, which any change of the case would
//! change along with the schema's kept files that convert to them. So the
//! current files are what this build saves of schema 75's.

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

/// The stream itself has started by the save, and not where the kept file's
/// did: a case here that comes to start there goes back to its stream. A
/// state schema 75 saved while its start waited is held to this build's rule
/// too: loaded, and fed the rows to that save, it is the stream's own state,
/// to the bit where this platform wrote the file.
#[test]
fn the_kept_starts_are_of_streams_that_start_elsewhere() {
    if regenerating() {
        return;
    }
    let run = |m: &dyn cases::Run| {
        let v = rmpv::decode::read_value(&mut named(&m.state()).as_slice()).unwrap();
        let est = at(&v, &["model", "Sarima", "est", "0"]).unwrap().clone();
        let started = at(&est, &["run", "x"]).is_some();
        let held = at(&est, &["buf", "w"]).and_then(rmpv::Value::as_array);
        let tried = at(&est, &["sw"]).and_then(rmpv::Value::as_f64);
        (started, held.map_or(0, Vec::len), tried)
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
        let is = run(&*stream);
        let kept = run(&*saved(to).0);
        println!("{started}: the stream {is:?}, the kept file {kept:?}");
        assert!(is.0 && kept.0, "{started}: {is:?} {kept:?}");
        assert_ne!(is.2, kept.2, "{started}");
        let f = set.iter().find(|f| f.name == waiting).unwrap();
        let mut m = load(from, &f.bytes()).unwrap();
        for r in &rows[from.before..to.before] {
            m.step(r);
        }
        let on = run(&*m);
        assert_eq!((on.0, on.1), (is.0, is.1), "{waiting}");
        let (a, b) = (on.2.unwrap(), is.2.unwrap());
        assert!((a - b).abs() < 1e-9 * b, "{waiting}: {a} {b}");
    }
}
