//! The forms of `bocpd`'s runs kept by their place (PLAN 987, schema 78),
//! out of `state_fixtures.rs` to keep it under the repository's size limit.

use super::*;

/// `bocpd_spaced` holds each: the tolerance in the configuration, a run
/// marked as kept too light, one that is not, and a count above 0.
/// `bocpd_spaced_capped` holds the count of the rows its cap took a run on.
/// Without the tolerance no file writes any of the four.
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
        let capped = of(&["n_capped"]).and_then(|n| n.as_u64());
        assert_eq!(
            capped.is_some_and(|n| n > 0),
            f.name == "bocpd_spaced_capped",
            "{}: {capped:?}",
            f.name
        );
        if f.name == "bocpd_spaced_capped" {
            held += 1;
            assert_eq!(runs.as_array().unwrap().len(), 5);
        } else if f.name == "bocpd_spaced" {
            held += 1;
            assert_eq!(tol.and_then(|t| t.as_f64()), Some(0.3));
            assert!(count.and_then(|n| n.as_u64()).is_some_and(|n| n > 0));
            assert!(marked.contains(&true) && marked.contains(&false));
        } else {
            let given = f.name.starts_with("bocpd_start").then_some(0.5);
            assert_eq!(tol.and_then(|t| t.as_f64()), given, "{}", f.name);
            assert_eq!(count, None, "{}", f.name);
            assert!(given.is_some() || !marked.contains(&true), "{}", f.name);
        }
    }
    assert_eq!(held, 2);
}

/// `bocpd_start` holds the prior its first rows set with its degrees of
/// freedom, `d + 1 + (d + 1)/2`, and `bocpd_start_warming` the rows it is
/// made from; each holds the rule and the threshold. No other file writes any
/// of the three.
#[test]
fn a_prior_of_the_shrunk_start_is_written_and_read() {
    if regenerating() {
        return;
    }
    let mut held = Vec::new();
    for f in frozen::ALL.iter().filter(|f| f.variant == "Bocpd") {
        let v = rmpv::decode::read_value(&mut &f.bytes()[..]).unwrap();
        let of = |keys: &[&str]| at(&v, &[&["model", "Bocpd"], keys].concat()).cloned();
        let nu0 = of(&["data_prior", "nu0"]).and_then(|n| n.as_f64());
        let start = of(&["cfg", "extras", "start"]);
        let threshold = of(&["cfg", "extras", "warm_outlier_threshold"]);
        if f.name.starts_with("bocpd_start") {
            assert_eq!(start.as_ref().and_then(|s| s.as_str()), Some("shrunk"));
            assert_eq!(threshold.and_then(|t| t.as_f64()), Some(4.0));
            let warm = of(&["warm"]).and_then(|w| w.as_array().map(Vec::len));
            let d = of(&["cfg", "n_features"]).and_then(|k| k.as_f64()).unwrap();
            let rows = nu0.map(|nu0| nu0 - d - 1.0 == (d + 1.0) / 2.0);
            held.push((f.name, rows, warm.unwrap_or(0) > 0));
        } else {
            assert_eq!((nu0, start, threshold), (None, None, None), "{}", f.name);
        }
    }
    held.sort_by_key(|h| h.0);
    assert_eq!(
        held,
        [
            ("bocpd_start", Some(true), false),
            ("bocpd_start_warming", None, true),
        ]
    );
}
