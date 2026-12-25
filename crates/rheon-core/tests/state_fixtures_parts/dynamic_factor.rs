//! The forms of the dynamic factor model's layout (PLAN 811), each frozen
//! non-empty by some fixture: the start buffering, withheld before its fit,
//! with a fit on trial, short of convergence, on a bound and with a series
//! fitted exactly, and gone; the smoother's ring absent, empty and full; the
//! statistics written, every sum of them, once a fit is on trial and empty
//! before and for given parameters; the intercepts and the means they are read from
//! written and zero. Kept apart from `state_fixtures.rs` to
//! hold that file under the repository's source-size cap.

use super::*;

fn decoded(name: &str) -> rmpv::Value {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no fixture {name}"));
    rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
}

fn model<'a>(v: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    at(v, &["model", "DynamicFactor", key]).filter(|x| !x.is_nil())
}

fn len(v: Option<&rmpv::Value>) -> usize {
    v.and_then(rmpv::Value::as_array).map_or(0, Vec::len)
}

#[test]
fn the_dynamic_factor_forms_are_written() {
    if regenerating() {
        return;
    }
    let names = [
        "dynamic_factor",
        "dynamic_factor_first_rows",
        "dynamic_factor_buffering",
        "dynamic_factor_on_trial",
        "dynamic_factor_independent",
        "dynamic_factor_given",
        "dynamic_factor_decayed",
        "dynamic_factor_not_converged",
        "dynamic_factor_boundary",
        "dynamic_factor_fitted_exactly",
    ];
    let mut helds = Vec::new();
    let mut trials = Vec::new();
    for name in names {
        let v = decoded(name);
        let start = model(&v, "start");
        let ring = model(&v, "ring");
        let stats = model(&v, "stats");
        let prm = model(&v, "prm").expect("parameters");
        let given = name == "dynamic_factor_given";
        let started = matches!(name, "dynamic_factor" | "dynamic_factor_decayed") || given;
        assert_eq!(start.is_none(), started, "{name}: the start");
        let mut fitted = started && !given;
        if let Some(s) = start {
            // The start's test: the series' own sums and the largest weight
            // from the first row, the evidence and the fits once one has
            // gone on trial.
            let t = at(s, &["trial"]).expect("a trial");
            let of = |key: &str| at(t, &[key]).unwrap_or_else(|| panic!("{name}: no {key}"));
            for key in ["count", "mean", "ss"] {
                assert!(held(of(key)) > 0, "{name}: each series' {key}");
            }
            assert!(of("w_max").as_f64().unwrap() > 0.0, "{name}");
            let fits = of("fits").as_u64().unwrap();
            assert_eq!(of("evidence").as_f64().unwrap() > 0.0, fits > 0, "{name}");
            trials.push((of("running").as_bool().unwrap(), fits > 0));
            fitted = fits > 0;
            assert!(len(at(s, &["rows"])) > 0, "{name}: buffered rows");
            helds.push(
                at(s, &["held"])
                    .and_then(|h| h.as_str())
                    .unwrap()
                    .to_owned(),
            );
        }
        assert_eq!(
            held(stats.expect("statistics")) > 0,
            fitted,
            "{name}: the EM statistics, kept once a fit goes on trial"
        );
        // Each of the statistics' sums: a series' means are about zero
        // without an intercept.
        for (field, about) in [
            ("aa", true),
            ("vi", true),
            ("ybar", false),
            ("fbar", false),
            ("cyf", true),
            ("myy", true),
            ("gff", true),
            ("rss", true),
            ("lev", true),
            ("sqi", true),
        ] {
            let on = fitted && (about || name != "dynamic_factor_decayed");
            let got = at(stats.unwrap(), &[field]).unwrap_or_else(|| panic!("{name}: no {field}"));
            assert_eq!(held(got) > 0, on, "{name}: the statistics' {field}");
        }
        // The rows' squared weights, and the decay a row of weight 0 leaves
        // for the next learned one.
        let number = |v: Option<&rmpv::Value>| v.and_then(rmpv::Value::as_f64).expect("a number");
        assert_eq!(
            number(at(stats.unwrap(), &["sq"])) > 0.0,
            fitted,
            "{name}: the squared weights"
        );
        let pending = number(model(&v, "pending"));
        assert_eq!(
            pending < 1.0,
            name == "dynamic_factor_decayed",
            "{name}: the decay not yet taken, {pending}"
        );
        // The intercepts are a fitted start's, and zero without one.
        assert_eq!(
            at(prm, &["mu"]).map_or(0, held) > 0,
            fitted && name != "dynamic_factor_decayed",
            "{name}: the intercepts"
        );
        if started || fitted {
            assert!(held(prm) > 0, "{name}: fitted parameters");
            assert!(held(model(&v, "p").unwrap()) > 0, "{name}: the filter");
        }
        match name {
            "dynamic_factor" | "dynamic_factor_given" => {
                let r = ring.expect("a ring");
                let lag = at(r, &["lag"]).and_then(rmpv::Value::as_u64).unwrap();
                assert_eq!(len(at(r, &["slots"])) as u64, lag, "{name}: a full ring");
                assert!(held(r) > 0, "{name}: slots written");
            }
            "dynamic_factor_buffering" | "dynamic_factor_on_trial" => {
                let r = ring.expect("a ring");
                assert_eq!(len(at(r, &["slots"])), 0, "{name}: an empty ring");
            }
            _ => assert!(ring.is_none(), "{name}: no smoother"),
        }
    }
    trials.sort_unstable();
    trials.dedup();
    // Before a fit, and with one on trial.
    assert!(trials.contains(&(false, false)) && trials.contains(&(true, true)));
    helds.sort();
    helds.dedup();
    assert_eq!(
        helds,
        [
            "buffering",
            "fitted_exactly",
            "not_converged",
            "not_identified",
            "on_bound"
        ]
    );
}
