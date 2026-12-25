//! `Level::identified` on sums given directly, each family's bound either
//! side: the counts' from their trigamma variance in closed form, the
//! estimated dispersion's from scipy's `chi2.ppf`.

use super::*;
use crate::family::Family;
use crate::glm::GlmLink;

fn family(family: GlmFamily, power: f64) -> Family {
    Family {
        family,
        link: if family == GlmFamily::Binomial {
            GlmLink::Logit
        } else {
            GlmLink::Log
        },
        power,
    }
}

/// A change to a level, and what it breaks.
type Edit = (&'static str, fn(&mut Level));

/// A level's sums: `Σ w y` = `swy`, `Σ w²` = `w2`, `Σ w y²` = `wy2`, and
/// under an offset the rows' own `Σ w`.
fn level(swy: f64, w2: f64, wy2: f64, raw: Option<f64>) -> Level {
    Level {
        xy: vec![swy, 0.0],
        wy2,
        w2,
        raw,
    }
}

/// The Poisson's level is identified from `m = Σwy Σw / Σw²` effective events
/// once `1 / (m − 0.5) ≤ cut²`, at weights that are not 1.
#[test]
fn a_counts_level_needs_its_effective_events() {
    let fam = family(GlmFamily::Poisson, 1.0);
    let (sw, w2) = (7.0, 3.0);
    for cut in [0.25, 2.0] {
        let need = 0.5 + 1.0 / (cut * cut);
        for (m, is) in [(need * (1.0 + 1e-9), true), (need * (1.0 - 1e-9), false)] {
            let lv = level(m * w2 / sw, w2, 0.0, None);
            assert_eq!(lv.identified(&fam, sw, cut, 0.95), is, "cut {cut} m {m}");
        }
    }
    // Under half an event there is no level, however wide the cut.
    for (m, is) in [(0.4, false), (0.6, true)] {
        let lv = level(m * w2 / sw, w2, 0.0, None);
        assert_eq!(lv.identified(&fam, sw, 100.0, 0.95), is, "m {m}");
    }
    // Half an event exactly (`Σwy Σw / Σw² = 1 · 2 / 4`), no bound at all.
    let lv = level(1.0, 4.0, 0.0, None);
    assert!(!lv.identified(&fam, 2.0, f64::INFINITY, 0.95));
}

/// The negative binomial's adds `α Σw²/(Σw)²`, the overdispersion's own share.
#[test]
fn an_overdispersed_counts_level_needs_more_events() {
    let alpha = 0.05;
    let fam = family(GlmFamily::NegativeBinomial, alpha);
    let (sw, w2, cut) = (7.0_f64, 3.0, 0.25);
    let need = 0.5 + 1.0 / (cut * cut - alpha * w2 / (sw * sw));
    for (m, is) in [(need * (1.0 + 1e-9), true), (need * (1.0 - 1e-9), false)] {
        let lv = level(m * w2 / sw, w2, 0.0, None);
        assert_eq!(lv.identified(&fam, sw, cut, 0.95), is, "m {m}");
    }
    for (m, is) in [(0.4, false), (0.6, true)] {
        let lv = level(m * w2 / sw, w2, 0.0, None);
        assert_eq!(lv.identified(&fam, sw, 100.0, 0.95), is, "m {m}");
    }
    let lv = level(1.0, 4.0, 0.0, None);
    assert!(!lv.identified(&fam, 2.0, f64::INFINITY, 0.95));
}

/// The binomial's needs both outcomes: `1/(m₁ − 0.5) + 1/(m₀ − 0.5) ≤ cut²`,
/// `m₁` and `m₀` the effective ones and zeros.
#[test]
fn a_shares_level_needs_both_outcomes() {
    let fam = family(GlmFamily::Binomial, 0.0);
    let (w2, cut) = (3.0_f64, 0.5_f64);
    let identified = |m1: f64, m0: f64, cut: f64| {
        let sw = ((m1 + m0) * w2).sqrt();
        level(m1 * w2 / sw, w2, 0.0, None).identified(&fam, sw, cut, 0.95)
    };
    let need = 0.5 + 1.0 / (cut * cut - 1.0 / (10.0 - 0.5));
    assert!(identified(10.0, need * (1.0 + 1e-9), cut));
    assert!(!identified(10.0, need * (1.0 - 1e-9), cut));
    assert!(identified(need * (1.0 + 1e-9), 10.0, cut));
    assert!(!identified(need * (1.0 - 1e-9), 10.0, cut));
    // Under half of either there is no level, however wide the cut.
    assert!(!identified(0.4, 30.0, 100.0));
    assert!(!identified(30.0, 0.4, 100.0));
    assert!(identified(0.6, 30.0, 100.0));
    assert!(identified(30.0, 0.6, 100.0));
    // Half of either exactly: `Σw = 4`, `Σw² = 4`, and `m` of 0.5 and 3.5.
    for swy in [0.5, 3.5] {
        let lv = level(swy, 4.0, 0.0, None);
        assert!(!lv.identified(&fam, 4.0, f64::INFINITY, 0.95), "Σwy {swy}");
    }
    // Every outcome 1: a share of 1 has no log-odds.
    assert!(!level(7.0, w2, 0.0, None).identified(&fam, 7.0, 100.0, 0.95));
}

/// An estimated dispersion is identified where `ν s²/s*²` is at most the
/// `χ²_ν` quantile at `α = (1 − confidence) 6/(π² k²)`, `k = 1 + log₂(ν + 1)`,
/// `s² = (Σwy² − Σwy ȳ)/(Σw − Σw²/Σw)` and `s*² = (cut Σwy)²/Σw²`; under an
/// offset the rows' own `Σw` in both degrees of freedom.
#[test]
fn an_estimated_dispersions_level_is_held_to_scipys_quantile() {
    // (Σw, Σw², rows' own Σw, Σwy, cut, confidence, ν, the quantile).
    let cases = [
        (
            10.0,
            14.0,
            None,
            25.0,
            0.25,
            0.95,
            6.142857142857143,
            0.5258120582183842,
        ),
        (8.0, 5.0, Some(12.0), 4.0, 0.5, 0.9, 18.2, 5.619573421346519),
        (3.0, 4.5, None, 6.0, 1.0, 0.5, 1.0, 0.009098278469641034),
        (
            400.0,
            500.0,
            None,
            800.0,
            0.25,
            0.99,
            319.0,
            231.67192720170755,
        ),
    ];
    for (which, power) in [(GlmFamily::Gamma, 2.0), (GlmFamily::Tweedie, 1.5)] {
        let fam = family(which, power);
        for (sw, w2, raw, swy, cut, confidence, nu, q) in cases {
            let most = (cut * swy) * (cut * swy) / w2;
            let spread = most * q / nu;
            let ybar = swy / sw;
            let rows = raw.unwrap_or(sw) - w2 / sw;
            for (s2, is) in [
                (spread * (1.0 - 1e-6), true),
                (spread * (1.0 + 1e-6), false),
            ] {
                let lv = level(swy, w2, swy * ybar + s2 * rows, raw);
                assert_eq!(
                    lv.identified(&fam, sw, cut, confidence),
                    is,
                    "{which:?} Σw {sw} s² {s2}"
                );
            }
        }
    }
}

/// No level is identified without weight, a squared weight, a target above 0
/// and, for an estimated dispersion, a row's worth of degrees of freedom.
#[test]
fn a_level_without_its_sums_is_not_identified() {
    let poisson = family(GlmFamily::Poisson, 1.0);
    let good = level(50.0, 3.0, 0.0, None);
    assert!(good.identified(&poisson, 7.0, 0.25, 0.95));
    for sw in [0.0, -7.0, f64::INFINITY, f64::NAN] {
        assert!(!good.identified(&poisson, sw, 100.0, 0.95), "Σw {sw}");
    }
    assert!(!level(50.0, 0.0, 0.0, None).identified(&poisson, 7.0, 0.25, 0.95));
    for swy in [0.0, -50.0, f64::NAN] {
        assert!(
            !level(swy, 3.0, 0.0, None).identified(&poisson, 7.0, 100.0, 0.95),
            "Σwy {swy}"
        );
    }
    let gamma = family(GlmFamily::Gamma, 2.0);
    // One row's worth: `(Σw)² = Σw²`, no degree of freedom for the spread.
    assert!(!level(5.0, 4.0, 12.5, None).identified(&gamma, 2.0, 100.0, 0.95));
    assert!(!level(5.0, 4.0, 12.5, Some(2.0)).identified(&gamma, 2.0, 100.0, 0.95));
    // A cut of 0 allows no spread at all.
    assert!(!level(5.0, 1.0, 12.5, None).identified(&gamma, 2.0, 0.0, 0.95));
}

/// A row ages each sum by its own degree: `Σwy`, `Σwy²` and the rows' own
/// `Σw` by `λ`, `Σw²` by `λ²`.
#[test]
fn a_row_ages_each_sum_by_its_degree() {
    for raw in [None, Some(12.0)] {
        let mut lv = Level {
            xy: vec![8.0, -4.0],
            wy2: 20.0,
            w2: 16.0,
            raw,
        };
        lv.decay(0.5);
        assert_eq!(lv.xy, [4.0, -2.0]);
        assert_eq!((lv.wy2, lv.w2, lv.raw), (10.0, 4.0, raw.map(|r| r / 2.0)));
    }
}

/// A restored level is taken only with each sum finite and each weight's at
/// least 0, at the length and the offset the spec gives.
#[test]
fn a_restored_levels_sums_are_checked() {
    let with = |raw: Option<f64>| level(1.0, 1.0, 1.0, raw);
    assert!(with(None).sound(2, false));
    for r in [0.0, 3.0] {
        assert!(with(Some(r)).sound(2, true), "{r}");
    }
    for r in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(!with(Some(r)).sound(2, true), "{r}");
    }
    assert!(!with(None).sound(2, true));
    assert!(!with(Some(1.0)).sound(2, false));
    // A level not yet given a row holds nothing but zeros.
    assert!(Level::new(2, false).sound(2, false));
    // Each sum of a stream is finite, and the squares' and the squared
    // weights' at least 0; `xy`'s sign is the targets'.
    let broken = |edit: fn(&mut Level)| {
        let mut lv = with(None);
        edit(&mut lv);
        !lv.sound(2, false)
    };
    let edits: [Edit; 10] = [
        ("xy[0] NaN", |l| l.xy[0] = f64::NAN),
        ("xy[1] infinite", |l| l.xy[1] = f64::INFINITY),
        ("xy[1] -infinite", |l| l.xy[1] = f64::NEG_INFINITY),
        ("xy short", |l| l.xy.truncate(1)),
        ("wy2 below 0", |l| l.wy2 = -1.0),
        ("wy2 infinite", |l| l.wy2 = f64::INFINITY),
        ("wy2 NaN", |l| l.wy2 = f64::NAN),
        ("w2 below 0", |l| l.w2 = -1.0),
        ("w2 infinite", |l| l.w2 = f64::INFINITY),
        ("w2 NaN", |l| l.w2 = f64::NAN),
    ];
    for (what, edit) in edits {
        assert!(broken(edit), "{what}");
    }
}
