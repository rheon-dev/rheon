//! The forms of `bocpd`'s runs kept by their place (PLAN 987, schema 78),
//! out of `state_fixtures.rs` to keep it under the repository's size limit.

use super::*;

/// `bocpd_spaced` holds each: the tolerance in the configuration, a run
/// marked as kept too light, one that is not, and a count above 0. Without
/// the tolerance no file writes any of the three.
#[test]
fn a_run_kept_by_its_place_is_written_and_read() {
    if regenerating() {
        return;
    }
    let mut held = 0;
    for f in frozen::ALL.iter().filter(|f| f.variant == "Bocpd") {
        let v = rmpv::decode::read_value(&mut &f.bytes()[..]).unwrap();
        let of = |keys: &[&str]| at(&v, &[&["model", "Bocpd"], keys].concat()).cloned();
        let runs = of(&["runs"]).unwrap();
        let marked: Vec<bool> = runs
            .as_array()
            .unwrap()
            .iter()
            .map(|r| at(r, &["was_light"]).is_some_and(|m| m.as_bool() == Some(true)))
            .collect();
        let (tol, count) = (
            of(&["cfg", "extras", "max_break_date_error"]),
            of(&["n_recovered"]),
        );
        if f.name == "bocpd_spaced" {
            held += 1;
            assert_eq!(tol.and_then(|t| t.as_f64()), Some(0.3));
            assert!(count.and_then(|n| n.as_u64()).is_some_and(|n| n > 0));
            assert!(marked.contains(&true) && marked.contains(&false));
        } else {
            assert_eq!((tol, count), (None, None), "{}", f.name);
            assert!(!marked.contains(&true), "{}", f.name);
        }
    }
    assert_eq!(held, 1);
}
