//! What the start decides does not turn on the units of the returns, of the
//! inputs or of the weights, and its FIGARCH likelihood accepts the points
//! the filter does.

use super::*;
use crate::garch::filter::Filter;
use crate::garch::{Garch, GarchCfg};
use crate::model::OnlineModel;

/// An information of three parameters, the second in the inputs' unit and
/// plainly apart from the first, whose units take its diagonal to the ends of
/// the doubles: `units[i] units[j]` on each entry.
fn info(units: [f64; 3], r: f64) -> Vec<f64> {
    let c = [1.0, r, 0.2, r, 1.0, 0.1, 0.2, 0.1, 1.0];
    (0..9).map(|e| c[e] * units[e / 3] * units[e % 3]).collect()
}

/// The verdict is the unit-free matrix's at every scale: the product of two
/// diagonal entries leaves the doubles where neither entry does.
#[test]
fn collinearity_does_not_turn_on_the_units() {
    assert!(!collinear(&[1.0, 0.0, 0.0, 1e-200], 2, 2));
    assert!(!collinear(&[1e-200, 0.0, 0.0, 1e-200], 2, 2));
    assert!(!collinear(&[1e200, 0.0, 0.0, 1e200], 2, 2));
    for a in [1e-150, 1e-80, 1.0, 1e80, 1e150] {
        for b in [1e-150, 1e-80, 1.0, 1e80, 1e150] {
            // `1 − r²` is the pivot: 0.51, 2e-8 and 2e-12 against 1e-10.
            for (r, is) in [
                (0.7, false),
                (1.0 - 1e-8, false),
                (1.0 - 1e-12, true),
                (1.0, true),
            ] {
                let h = info([a, b, 1.0], r);
                assert_eq!(collinear(&h, 3, 2), is, "units {a:e} {b:e} r {r}");
            }
        }
    }
}

/// A GARCH with one input, `n` rows at the returns' and the inputs' units
/// `(ru, xu)` and the weight `w`: the first row that is predicted. `same`
/// makes the input a constant, which is `ω`'s own.
fn first_served((ru, xu): (f64, f64), w: f64, same: bool) -> Option<usize> {
    let mut m = Garch::new(GarchCfg {
        n_inputs: 1,
        n_targets: 1,
        vol: GarchVol::Garch,
        dist: GarchDist::Normal,
        truncation: None,
        variance_targeting: false,
        warm_rows: 400,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    })
    .unwrap();
    let mut s = 5u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let (mut v, mut e) = (1.0, 0.0);
    for i in 0..1_700 {
        let x = if same { 1.0 } else { u() };
        v = 0.05 + 0.1 * e * e + 0.8 * v + 0.5 * x;
        e = f64::sqrt(v) * (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
        m.step(&[x * xu], &[Some(e * ru)], f64::from(u8::from(i > 0)), w);
        if m.started_at(0) {
            return Some(i);
        }
    }
    None
}

/// The start ends on the same row whatever the units of the returns and of
/// the weights, and waits in all of them where the input is a constant.
#[test]
fn a_start_with_an_input_ends_on_the_same_row_in_every_unit() {
    let want = first_served((1.0, 1.0), 1.0, false);
    assert!(want.is_some_and(|i| i < 1_699), "{want:?}");
    assert_eq!(first_served((1.0, 1.0), 1.0, true), None);
    for (ru, w) in [
        (1e-39, 1.0),
        (1e-20, 1.0),
        (1e30, 1.0),
        (1e50, 1.0),
        (1.0, 1e-100),
        (1.0, 1e100),
        (1e18, 1e-100),
        (1e50, 1e-100),
        (1e-15, 1e100),
        (1e-39, 1e100),
        (1e50, 1e100),
        (1e-39, 1e-100),
    ] {
        assert_eq!(
            first_served((ru, 1.0), w, false),
            want,
            "returns {ru:e} weights {w:e}"
        );
        assert_eq!(
            first_served((ru, 1.0), w, true),
            None,
            "returns {ru:e} weights {w:e}"
        );
    }
    for xu in [1e-30, 1e-6, 1e6, 1e30] {
        assert_eq!(first_served((1.0, xu), 1.0, false), want, "inputs {xu:e}");
    }
}

/// On the face `β = φ + d` the first weight is `−2.8e-17` by rounding. A
/// return of 1e10 among returns of 1 then took the next variance to about
/// −2,775 and the point was refused, and one of 1e8 took a quarter off it,
/// though the filter reads that weight as 0. Under a part in 10¹⁰ of the
/// variance the weight is left as it is.
#[test]
fn the_figarch_start_reads_a_weight_rounded_below_0_as_the_filter_does() {
    let m = 50;
    let on_face = [0.1, 0.1, 0.2, 0.1 + 0.2];
    assert!(on_face[2] - on_face[3] + on_face[1] < 0.0);
    let inside = [0.1, 0.1, 0.2, 0.25];
    for far in [1.0, 1e2, 1e3, 1e4, 1e6, 1e8, 1e10, 1e15] {
        let mut rows: Vec<[f64; 2]> = (0..120)
            .map(|i| [f64::from(i % 5) * 0.5 - 1.0, 1.0])
            .collect();
        rows[60] = [far, 1e-20];
        for theta in [on_face, inside] {
            let got = figarch_likelihood(&rows, 1.0, m, &theta, false).f;
            let with_slopes = figarch_likelihood(&rows, 1.0, m, &theta, true).f;
            let mut f = Filter::new(GarchVol::Figarch, 4, m, 1.0);
            let mut want = 0.0;
            for [e, w] in &rows {
                let h = f.variance(GarchVol::Figarch, &theta, &[], 4, 1.0);
                assert!(h > 0.0);
                want -= 0.5 * w * ((std::f64::consts::TAU * h).ln() + e * e / h);
                f.push(GarchVol::Figarch, *e, h, &[0.0; 4]);
            }
            for f in [got, with_slopes] {
                assert!(
                    (f / want - 1.0).abs() < 1e-10,
                    "{far:e} {theta:?}: {f} for {want}"
                );
            }
        }
    }
}
