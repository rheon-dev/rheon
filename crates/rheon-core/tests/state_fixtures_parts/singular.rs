//! The marks of a fit withheld for its condition (PLAN 1166), out of
//! `state_fixtures.rs` to keep it under the repository's size limit.

use super::*;

/// A withheld fit is marked in fields a state has always had, by values no
/// earlier state held together: on `huber` and `quantile` coefficients beside
/// no data shares; on the one pass of `expectile` coefficients, not all 0, of
/// a target with no fit, and over a window NaN ones. A served fit of a raised
/// system has the values of any fit's. The marks are what each file holds,
/// and what this build reads there: a withheld fit serves nothing on the row
/// after the load, and a raised one does.
#[test]
fn a_withheld_fits_mark_is_written_and_read() {
    if regenerating() {
        return;
    }
    fn rows(v: &rmpv::Value) -> Vec<Vec<f64>> {
        let row = |v: &rmpv::Value| {
            let v = v.as_array().unwrap();
            v.iter().map(|x| x.as_f64().unwrap()).collect()
        };
        v.as_array().unwrap().iter().map(row).collect()
    }
    let all_nan = |v: &Vec<f64>| v.iter().all(|x| x.is_nan());
    let finite = |v: &Vec<f64>| v.iter().all(|x| x.is_finite()) && v.iter().any(|&x| x != 0.0);
    let mut held = Vec::new();
    for f in frozen::ALL {
        let Some((kind, withheld)) = (f.name.strip_suffix("_withheld").map(|k| (k, true)))
            .or_else(|| f.name.strip_suffix("_raised").map(|k| (k, false)))
        else {
            continue;
        };
        if !matches!(f.variant, "Robust" | "Expectile") {
            continue;
        }
        let v = rmpv::decode::read_value(&mut &f.bytes()[..]).unwrap();
        let m = at(&v, &["model", f.variant]).unwrap();
        let of = |key: &str| at(m, &[key]).unwrap_or_else(|| panic!("{}: no {key}", f.name));
        let beta = rows(of("beta"));
        assert_eq!(beta.len(), 2, "{}: a row a target", f.name);
        if f.variant == "Robust" {
            // The slopes': the intercept has none.
            let shares: Vec<_> = rows(of("support"))
                .iter()
                .map(|v| v[1..].to_vec())
                .collect();
            assert_eq!(shares.len(), 2, "{}", f.name);
            assert!(beta.iter().all(finite), "{}: {beta:?}", f.name);
            assert_eq!(shares.iter().all(all_nan), withheld, "{}", f.name);
            assert_eq!(shares.iter().all(finite), !withheld, "{}", f.name);
        } else {
            let fitted = of("fitted").as_array().unwrap();
            assert_eq!(fitted.len(), 2, "{}", f.name);
            for fitted in fitted {
                assert_eq!(fitted.as_bool(), Some(!withheld), "{}", f.name);
            }
            let windowed = kind == "expectile_window";
            let kept = beta.iter().all(finite);
            assert_eq!(kept, !(withheld && windowed), "{}: {beta:?}", f.name);
            assert_eq!(beta.iter().all(all_nan), !kept, "{}: {beta:?}", f.name);
        }
        // The first row after the save, and every one of these streams'.
        for out in f.outs() {
            assert!(
                out.pred.iter().all(|p| p.is_nan() == withheld),
                "{}",
                f.name
            );
        }
        held.push(f.name);
    }
    held.sort_unstable();
    assert_eq!(
        held,
        [
            "expectile_raised",
            "expectile_window_raised",
            "expectile_window_withheld",
            "expectile_withheld",
            "huber_raised",
            "huber_withheld",
            "quantile_raised",
            "quantile_withheld",
        ]
    );
}
