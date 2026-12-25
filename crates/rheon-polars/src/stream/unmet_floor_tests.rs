//! The warning that a `quantile` fit's rows never carry its coefficients:
//! when it is raised, and what it says.

use super::*;

fn spec(features: &str, extra: &str) -> Spec {
    let mut s: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "quantile", "quantile": 0.9}},
            "targets": ["y"], "features": [{features}]{extra}}}"#
    ))
    .unwrap();
    s.check().unwrap();
    s
}

/// What `unidentified` raises for an instance whose rows' Kish size tends to
/// `kish`, its coefficients needing `need`.
fn said(spec: &Spec, decay: Decay, kish: f64, need: f64) -> Vec<String> {
    let mut notified = Notified::default();
    unidentified(&mut notified, spec, decay, kish, need);
    assert_eq!(notified.unreachable, !notified.pending.is_empty());
    notified.pending.into_iter().map(|n| n.body).collect()
}

/// Said when the rows' Kish size tops out under what the coefficients need.
/// A size of 1 or less is one observation's and says nothing of the decay,
/// and a size at the need reaches it.
#[test]
fn said_only_where_the_size_is_between_one_row_and_the_need() {
    let sp = spec(r#""x0", "x1""#, r#", "half_life": 5.0"#);
    let h = Decay::Halflife(5.0);
    for kish in [1.001, 2.0, 22.499] {
        assert_eq!(said(&sp, h, kish, 22.5).len(), 1, "kish {kish}");
    }
    for kish in [0.0, 0.5, 1.0, 22.5, 23.0, 1e9, f64::INFINITY, f64::NAN] {
        assert!(said(&sp, h, kish, 22.5).is_empty(), "kish {kish}");
    }
}

/// Rows `d` half-lives apart top out at `(1 + λ)/(1 − λ)` with `λ = 2^−d`,
/// that is at `d = (2/ln 2)·atanh(1/n)` for a size `n`; reaching `need`
/// takes a half-life `atanh(1/kish)/atanh(1/need)` times the one in hand:
/// here `5·atanh(0.1)/atanh(1/22.5) = 11.28`.
#[test]
fn it_names_the_half_life_the_need_takes() {
    let tail = ", or use fewer features, as \
                https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready \
                explains.";
    let head = "every prediction has been withheld (withheld_reason \"not_identified\") for \
                the last half-life, with the model within 5% of its steady state.";
    let sp = spec(r#""x0", "x1""#, r#", "half_life": 5.0"#);
    assert_eq!(
        said(&sp, Decay::Halflife(5.0), 10.0, 22.5),
        [format!(
            "{head} At this decay, the rows' effective number (Kish's size) tops out near 10, \
             below the 22.5 that the model's 3 coefficients need, so predictions stay withheld. \
             Increase half_life above 11.3{tail}"
        )]
    );
    // On a clock the rows may yet come faster; one coefficient is said in
    // the singular.
    let clocked = spec(
        r#""x0""#,
        r#", "fit_intercept": false, "half_life": 5.0, "clock": "t", "gap_cap": 10.0"#,
    );
    let got = said(&clocked, Decay::Halflife(5.0), 3.0, 8.0);
    for part in [
        "At the row rate seen so far",
        "tops out near 3, below the 8 that the model's 1 coefficient ",
        "so predictions stay withheld unless the rows come faster.",
        "Increase half_life above 13.8, or use fewer features",
    ] {
        assert!(got[0].contains(part), "{part}: {got:?}");
    }
    // By `lam`: 0.9 a row is a half-life of 6.58 rows, the need takes
    // 14.84, a factor of 0.9544.
    let lam = spec(r#""x0", "x1""#, r#", "lam": 0.9"#);
    assert_eq!(
        said(&lam, Decay::Lam(0.9), 10.0, 22.5),
        [format!(
            "{head} At this decay, the rows' effective number (Kish's size) tops out near 10, \
             below the 22.5 that the model's 3 coefficients need, so predictions stay withheld. \
             Increase lam above 0.9544{tail}"
        )]
    );
}

/// Each half-life of a grid says its own, named.
#[test]
fn an_instance_of_a_grid_is_named() {
    let grid = spec(r#""x0""#, r#", "half_life": [5.0, 500.0]"#);
    let got = said(&grid, Decay::Halflife(5.0), 10.0, 22.5);
    assert!(
        got[0].starts_with(
            "the instance for half_life 5 (the part of the model that fits that half-life): "
        ),
        "{got:?}"
    );
}
