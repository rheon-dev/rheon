//! The kept bank fixture whose `expectile` loads with its raw moments seeded
//! from its sums (PLAN 678; rule 5's fiftieth exception, the user's,
//! 2026-12-06).

use super::Within;

/// The kept bank fixture of schema 72 with an `expectile` under a ridge
/// at a level other than 1/2 (PLAN 678; rule 5's fiftieth exception, the
/// user's, 2026-12-06, on U3, "switch, seeded"): from schema 73 its one
/// pass reads each slope's penalty from its feature's spread at the rows'
/// raw weights, kept beside its sums, where 72 read the spread at the
/// sides' weights. A kept state has none: it loads with them seeded from
/// its sums, so its penalty at the load is 2.1.0's, and saves bytes that
/// load back the same. Its rows before the save were fitted under the old
/// penalty, so it is not the current fixture's state.
pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema == 72 && name == "bank_refit_span"
}

/// Every `expectile` state `v` holds, at any depth.
fn expectiles(v: &rmpv::Value) -> Vec<&rmpv::Value> {
    match v {
        rmpv::Value::Map(m) => m
            .iter()
            .flat_map(|(k, v)| {
                if k.as_str() == Some("Expectile") {
                    vec![v]
                } else {
                    expectiles(v)
                }
            })
            .collect(),
        rmpv::Value::Array(a) => a.iter().flat_map(expectiles).collect(),
        _ => Vec::new(),
    }
}

/// A [`kept`] bank's `expectile` states, loaded and saved, hold
/// their raw moments seeded from the kept sums: per target, each feature's
/// side-weighted mean (`G`'s first column) and then its spread (`G`'s
/// diagonal), or its mean square without an intercept.
pub(crate) fn seeded_from_the_sums(kept: &rmpv::Value, ours: &rmpv::Value, what: &str) {
    let (old, new) = (expectiles(kept), expectiles(ours));
    assert!(
        !old.is_empty() && old.len() == new.len(),
        "{what}: the expectile states"
    );
    let key = |v: &rmpv::Value, k: &str| {
        v.as_map()
            .and_then(|m| m.iter().find(|(n, _)| n.as_str() == Some(k)))
            .map(|(_, v)| v.clone())
    };
    let floats = |v: &rmpv::Value| -> Vec<u64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap().to_bits())
            .collect()
    };
    let tri = |i: usize, j: usize| i * (i + 1) / 2 + j;
    for (o, n) in old.iter().zip(&new) {
        let cfg = key(o, "cfg").unwrap();
        let icpt = key(&cfg, "fit_intercept").and_then(|v| v.as_bool()) == Some(true);
        let nf = key(&cfg, "n_features").and_then(|v| v.as_u64()).unwrap() as usize;
        let gram = key(o, "gram").unwrap();
        let mom = key(n, "raw_moments").unwrap();
        for (g, r) in gram.as_array().unwrap().iter().zip(mom.as_array().unwrap()) {
            let g = floats(g);
            let want: Vec<u64> = if icpt {
                (1..=nf)
                    .map(|i| g[tri(i, 0)])
                    .chain((1..=nf).map(|i| g[tri(i, i)]))
                    .collect()
            } else {
                (0..nf).map(|i| g[tri(i, i)]).collect()
            };
            assert_eq!(floats(r), want, "{what}: seeded from the sums");
        }
    }
}

/// How far a [`kept`] fixture's `expectile` spec (`upper`) may
/// part from its frozen frames, relative to `1 + |frozen|`: its predictions,
/// residuals and coefficients; every other field, and every other spec, to
/// the bit. At its ridge of 1e-6 the penalty's spread moves the fit by a
/// small share of itself: measured on macOS arm64, 2026-12-06, the
/// predictions and residuals under 1e-5 and the coefficients up to 2.1e-5
/// (`coef[47]`, a slope of a group whose first rows hold it weakly); the
/// bound is 2.4 times the larger.
pub(crate) const WITHIN: &[Within] = &[("upper", &["pred_", "resid_", "coef"], 5e-5)];
