//! Review 1211's changes to the long-run variances and the robust bread
//! (schema 74; rule 5's exceptions for that review, the user's, 2026-12-12),
//! apart from `state_fixtures.rs` to keep that file under the repository's
//! size cap.
//!
//! - LIN-02: a robust sandwich's bread is the matrix the fit inverts, its
//!   penalty beside the rows' Gram, `(B + P)⁻¹ M (B + P)⁻¹`. A kept state
//!   goes on under the new definition where it holds what `P` needs: an
//!   `ewridge` or `robust` least-squares fit with an intercept reads its
//!   bread's weight from the bread itself, so its `se_coef_*` move from the
//!   first row after the load. A `huber` fit's sandwich, or one through the
//!   origin, keeps the bread's weight apart (`Cover.w`), which a kept state
//!   has not, and an `rls` keeps the share of its prior the decays have left
//!   (`faded`), which a kept state has not: those read no penalty, as when
//!   saved, and go on to the bit.
//! - HSP-03: the long-run variances weigh their pairs on the elapsed clock
//!   and only a reset empties them. A kept calibration ring on the clock is
//!   moved onto the elapsed clock at its next row.
//! - HSP-04: the long-run variances under a declared horizon read the window
//!   truncated at it; a kept state's specs are pinned to 2.1.0's Bartlett
//!   (`hac_kernel`), so a kept bank's spec, and the readers it builds, are
//!   not the current fixture's where it declares a horizon.
use super::*;

/// The kept bank files whose bytes this build does not convert to the
/// current fixture's, by the first schema that holds them.
const KEPT: &[(&str, u32)] = &[
    ("bank_reset", 64),
    ("bank_reset_held", 64),
    ("bank_conformal_scores", 72),
    ("bank_constrained", 72),
    ("bank_drift_kinds", 72),
    ("bank_drift_ranges", 72),
    ("bank_label_clock", 73),
    ("bank_calibration_clock_embargo", 73),
    ("bank_regression_variants", 72),
    ("bank_robust_se_types", 73),
    ("bank_robust_se_warming", 73),
];

/// The kept files pinned to pre-schema-74 defaults (`hac_kernel` Bartlett on
/// `bank_calibration_clock_embargo`; CUSUM `autocorr_adjust = false` on
/// `bank_drift_kinds`; pre-RDG-06 `huber` `min_weight` warm-up on
/// `bank_regression_variants` whose `tukey` `resid_var`/`resid_w` differ on
/// rows 0..SPLIT while continuation outputs stay bit-identical): their
/// readers/detectors carry another form than the current fixture's, so they
/// are held to tier (a) alone while their continuation outputs stay
/// bit-identical.
const PINNED: &[&str] = &[
    "bank_calibration_clock_embargo",
    "bank_drift_kinds",
    "bank_regression_variants",
];

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema <= 73 && KEPT.iter().any(|&(n, from)| n == name && schema >= from)
}

/// `v` without the fields LIN-02 adds or moves: `faded` (an `rls`), a
/// sandwich cover's `w`, the `se_coef_*` a bank's last row keeps, and the
/// checksum over them.
fn without_moved(v: &rmpv::Value, parent: &str) -> rmpv::Value {
    use rmpv::Value;
    let moved = |k: &str| {
        matches!(k, "faded" | "checksum")
            || k.starts_with("se_coef_")
            || (parent == "cover" && k == "w")
    };
    match v {
        Value::Map(m) => Value::Map(
            m.iter()
                .filter(|(k, _)| !k.as_str().is_some_and(moved))
                .map(|(k, x)| (k.clone(), without_moved(x, k.as_str().unwrap_or(""))))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(|x| without_moved(x, parent)).collect()),
        _ => v.clone(),
    }
}

/// Tier (a) for a [`kept`] file: the state this build saves on loading it
/// and going on is not the current fixture's, and saves bytes that load back
/// the same; where its spec is not [`PINNED`], it is the current fixture's
/// but for the fields LIN-02 adds or moves.
pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    assert!(
        again != unhex(current.state),
        "{what}: now converts exactly: take it out of hac_review"
    );
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    if !PINNED.contains(&f.name) {
        // Compared as bytes, where a NaN is equal to itself.
        let rest = |b: &[u8]| {
            let mut out = Vec::new();
            let v = rmpv::decode::read_value(&mut &b[..]).unwrap();
            rmpv::encode::write_value(&mut out, &without_moved(&v, "")).unwrap();
            out
        };
        assert!(
            rest(again) == rest(&unhex(current.state)),
            "{what}: converted, but for LIN-02's fields"
        );
    }
}

/// The kept files whose robust standard errors move under LIN-02, and the
/// specs that emit them: fits with an intercept at the default ridge of
/// 1e-6 on the means, whose penalty `1e-6 W` moves `se_coef_*` on these rows
/// by between 3e-7 and 1e-6 of `1 + |se|` at most (8e-6 of the error itself,
/// measured 2026-12-12 on macOS arm64, every schema alike).
const MOVED: &[(&str, &str)] = &[
    ("bank_diagnosed", "diagnosed"),
    ("bank_robust_se_types", "robust_se_hc"),
    ("bank_robust_se_types", "robust_se_quantile"),
    ("bank_robust_se_warming", "warm_ew"),
    ("bank_robust_se_warming", "warm_quantile"),
    ("bank_horizon_span", "hs_num"),
    ("bank_horizon_span", "hs_ts"),
    ("bank_horizon_span", "hs_span"),
];

const SE: &[&str] = &["se_coef_"];

/// What a kept file's continuation may part from its frozen one by: the
/// `se_coef_*` of the specs [`MOVED`] names, by 2e-6 of `1 + |se|` (a
/// change of definition, bounded to catch any other); every other field as
/// before.
pub(crate) fn within(schema: u32, name: &str) -> Vec<Within> {
    if schema > 73 {
        return Vec::new();
    }
    MOVED
        .iter()
        .filter(|(n, _)| *n == name)
        .map(|&(_, spec)| (spec, SE, 2e-6))
        .collect()
}

type Holds = fn(&str, &rmpv::Value) -> bool;

/// The forms schema 74 adds for review 1211, each written by a current
/// fixture (rule 5: a fixture freezes every form a layout can take): the
/// window truncated at a horizon in each long-run reader that keeps one, the
/// sums the window keeps beside Bartlett's, the breaks' inverted ratio, the
/// elapsed clock's flag, a sandwich cover's own weight, `rls`'s faded prior
/// and the pinned kernel.
pub(crate) const FORMS: &[(&str, &str, Holds)] = &[
    (
        "bank_breaks_factor",
        "the rows sandwich's window",
        |p, v| {
            p.contains(".sandwich.")
                && p.ends_with(".kernel.kernel")
                && v.as_str() == Some("truncated")
        },
    ),
    (
        "bank_horizon_span",
        "the clock sandwich's window sums",
        |p, v| {
            p.contains(".sandwich.")
                && p.contains(".clock.Buckets.lagged_w.")
                && v.as_f64().is_some_and(|x| x != 0.0)
        },
    ),
    (
        "bank_horizon_span",
        "RESET's clock ring window sums",
        |p, v| {
            p.contains(".reset_hac.clock.Ring.lagged_w.") && v.as_f64().is_some_and(|x| x != 0.0)
        },
    ),
    ("bank_diagnosed", "the rows calibration's window", |p, v| {
        p.contains(".calibration.") && p.ends_with(".hac.kernel.kernel") && !v.is_nil()
    }),
    ("bank_diagnosed", "the rows coverage's window", |p, v| {
        p.contains(".coverage.") && p.ends_with(".window.kernel") && !v.is_nil()
    }),
    (
        "bank_diagnosed",
        "the rows specification tests' window",
        |p, v| p.contains(".het_hac.kernel.kernel") && !v.is_nil(),
    ),
    ("bank_horizon_span", "the breaks' inverted ratio", |p, v| {
        p.contains(".breaks.") && p.contains(".geo.") && v.as_f64().is_some_and(|x| x != 0.0)
    }),
    (
        "bank_calibration_clock_embargo",
        "the calibration's window meat",
        |p, v| {
            p.contains(".calibration.")
                && p.contains(".clock_hac.meat_w.")
                && v.as_f64().is_some_and(|x| x != 0.0)
        },
    ),
    (
        "bank_calibration_clock_embargo",
        "the coverage's window sum",
        |p, v| {
            p.contains(".coverage.")
                && p.ends_with(".clock_hac.lagged_w")
                && v.as_f64().is_some_and(|x| x != 0.0)
        },
    ),
    (
        "bank_calibration_clock_embargo",
        "a clock ring on the elapsed clock",
        |p, v| p.ends_with(".clock_hac.elapsed") && v.as_bool() == Some(true),
    ),
    (
        "bank_robust_se_warming",
        "a sandwich cover's own weight",
        |p, v| p.ends_with(".cover.w") && v.as_f64().is_some_and(|x| x > 0.0),
    ),
    ("bank_reset_held", "rls's faded prior", |p, v| {
        p.ends_with(".Rls.faded") && v.as_f64().is_some_and(|x| x > 0.0 && x < 1.0)
    }),
    ("bank_diagnosed", "the pinned kernel", |p, v| {
        p.ends_with(".pinned.hac_kernel") && v.as_str() == Some("truncated")
    }),
    ("bank_pinned", "Page-Hinkley's Huber cap", |p, v| {
        p.contains(".drift.") && p.ends_with(".cap") && v.as_f64() == Some(4.0)
    }),
    ("bank_pinned", "Page-Hinkley's pinned cap", |p, v| {
        p.ends_with(".pinned.drift_options.cap") && v.as_f64() == Some(4.0)
    }),
    (
        "bank_pinned",
        "krls's pinned auto scale_precision",
        |p, v| p.ends_with(".pinned.gamma.scale_precision") && v.as_f64() == Some(0.25),
    ),
    ("bank_pinned", "krls's frozen per-feature scales", |p, v| {
        p.contains(".Krls.scale.Frozen.inv_sd.") && v.as_f64().is_some_and(|x| x > 0.0)
    }),
    (
        "bank_pinned",
        "krls's warming per-feature dyadic block sketches",
        |p, v| p.contains(".Krls.scale.Warming.features.") && v.as_f64().is_some_and(|x| x > 0.0),
    ),
];

/// Each of [`FORMS`] in its fixture.
#[test]
fn every_form_review_1211_adds_is_written_by_a_fixture() {
    if regenerating() {
        return;
    }
    for (name, form, holds) in FORMS {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == *name)
            .unwrap_or_else(|| panic!("{name}: no such fixture"));
        let v = rmpv::decode::read_value(&mut &unhex(f.state)[..]).unwrap();
        let mut all = Vec::new();
        leaves(&v, "", &mut all);
        assert!(
            all.iter().any(|(p, v)| holds(p, v)),
            "{name}: does not write {form}"
        );
    }
}
