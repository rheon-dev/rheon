//! `drift_kind` and `drift_options` (`spec/drift.rs`): each refusal, each
//! bound on both sides, and the detector each kind builds.

use rheon_core::DriftDetector;

use super::Spec;

fn spec(rest: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y"],
            "features": ["x"], "half_life": 10, "emit_drift": true{rest}}}"#
    ))
    .unwrap_or_else(|e| panic!("{rest}: {e}"))
}

fn refused(rest: &str) -> String {
    spec(rest).check().expect_err(rest)
}

fn passes(rest: &str) {
    spec(rest).check().unwrap_or_else(|e| panic!("{rest}: {e}"));
}

#[test]
fn a_kind_is_one_of_the_names() {
    for k in ["page_hinkley", "cusum", "adwin", "kswin"] {
        passes(&format!(r#", "drift_kind": "{k}""#));
    }
    let err = refused(r#", "drift_kind": "hddm""#);
    assert!(
        err.contains("drift_kind") && err.contains("\"adwin\""),
        "{err}"
    );
    // DDM and EDDM need their error.
    for k in ["ddm", "eddm"] {
        let err = refused(&format!(r#", "drift_kind": "{k}""#));
        assert!(err.contains("nor error_above_sigma is set"), "{err}");
        passes(&format!(
            r#", "drift_kind": "{k}", "drift_options": {{"error_above": 0}}"#
        ));
        passes(&format!(
            r#", "drift_kind": "{k}", "drift_options": {{"error_above_sigma": 3}}"#
        ));
        let err = refused(&format!(
            r#", "drift_kind": "{k}", "drift_options": {{"error_above": 1, "error_above_sigma": 3}}"#
        ));
        assert!(err.contains("Leave one out"), "{err}");
    }
}

#[test]
fn a_knob_without_its_switch_or_its_kind_is_refused() {
    let off = |rest: &str| {
        serde_json::from_str::<Spec>(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y"],
                "features": ["x"], "half_life": 10{rest}}}"#
        ))
        .unwrap()
        .check()
        .unwrap_err()
    };
    for (rest, key) in [
        (r#", "drift_kind": "adwin""#, "drift_kind"),
        (r#", "drift_options": {"delta": 0.1}"#, "drift_options"),
    ] {
        let err = off(rest);
        assert!(
            err.contains(&format!("{key} applies only when emit_drift is on")),
            "{err}"
        );
    }
    for (kind, key) in [
        ("adwin", "drift_delta"),
        ("kswin", "drift_threshold"),
        ("ddm", "drift_delta"),
    ] {
        let err = refused(&format!(
            r#", "drift_kind": "{kind}", "{key}": 1, "drift_options": {{"error_above": 1}}"#
        ));
        assert!(
            err.contains(&format!(
                "{key} applies to drift_kind \"page_hinkley\" and \"cusum\""
            )),
            "{err}"
        );
    }
    // A key the kind does not read, and one no kind reads.
    let err = refused(r#", "drift_kind": "adwin", "drift_options": {"alpha": 0.1, "seed": 2}"#);
    assert!(
        err.contains("drift_options gives alpha, seed, which drift_kind \"adwin\" does not read"),
        "{err}"
    );
    let err = refused(r#", "drift_kind": "cusum", "drift_options": {"delta": 0.1}"#);
    assert!(
        err.contains("\"cusum\" reads false_alarm_rate, autocorr_adjust"),
        "{err}"
    );
    let err = refused(r#", "drift_options": {"delta": 0.1}"#);
    assert!(
        err.contains("\"page_hinkley\" reads cap, false_alarm_rate"),
        "{err}"
    );
    assert!(
        serde_json::from_str::<Spec>(
            r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
                "half_life": 10, "emit_drift": true, "drift_options": {"nope": 1}}"#
        )
        .is_err()
    );
}

/// Every bound, each side of it.
#[test]
fn each_setting_is_held_to_its_range_on_both_sides() {
    let adwin = |o: &str| format!(r#", "drift_kind": "adwin", "drift_options": {{{o}}}"#);
    let kswin = |o: &str| format!(r#", "drift_kind": "kswin", "drift_options": {{{o}}}"#);
    let ddm =
        |o: &str| format!(r#", "drift_kind": "ddm", "drift_options": {{"error_above": 1, {o}}}"#);
    let eddm =
        |o: &str| format!(r#", "drift_kind": "eddm", "drift_options": {{"error_above": 1, {o}}}"#);
    for (bad, good) in [
        (adwin(r#""delta": 0"#), adwin(r#""delta": 1e-9"#)),
        (adwin(r#""delta": 1"#), adwin(r#""delta": 0.999"#)),
        (
            adwin(r#""scan_every_rows": 0"#),
            adwin(r#""scan_every_rows": 1"#),
        ),
        (adwin(r#""max_buckets": 0"#), adwin(r#""max_buckets": 1"#)),
        (adwin(r#""max_buckets": 65"#), adwin(r#""max_buckets": 64"#)),
        (
            adwin(r#""min_window_length": 0"#),
            adwin(r#""min_window_length": 1"#),
        ),
        (adwin(r#""max_width": 0"#), adwin(r#""max_width": 1"#)),
        (adwin(r#""range": 0"#), adwin(r#""range": 1e-300"#)),
        (adwin(r#""range": -1"#), adwin(r#""range": 2.5"#)),
        (
            adwin(r#""range": "windows""#),
            adwin(r#""range": "window""#),
        ),
        (
            adwin(r#""max_state_bytes": 0"#),
            adwin(r#""max_state_bytes": 4000"#),
        ),
        (kswin(r#""alpha": 0"#), kswin(r#""alpha": 0.5"#)),
        (kswin(r#""alpha": 1"#), kswin(r#""alpha": 0.999"#)),
        (kswin(r#""stat_size": 0"#), kswin(r#""stat_size": 1"#)),
        (
            kswin(r#""window_rows": 59, "stat_size": 30"#),
            kswin(r#""window_rows": 60, "stat_size": 30"#),
        ),
        // At or under 1 the minimum's own row passes `p_min + t s_min`, so
        // a stationary stream flags every `warm_start + 1` rows (review
        // 2026-11-23, DRIFT-7).
        (
            ddm(r#""drift_sigmas": 0"#),
            ddm(r#""drift_sigmas": 1.0001"#),
        ),
        (ddm(r#""drift_sigmas": 1"#), ddm(r#""drift_sigmas": 1.5"#)),
        (ddm(r#""drift_sigmas": 0.5"#), ddm(r#""drift_sigmas": 3"#)),
        (eddm(r#""beta": 0"#), eddm(r#""beta": 0.1"#)),
        (eddm(r#""beta": 1.0001"#), eddm(r#""beta": 1"#)),
        (
            r#", "drift_kind": "ddm", "drift_options": {"error_above": -1}"#.to_string(),
            r#", "drift_kind": "ddm", "drift_options": {"error_above": 0}"#.to_string(),
        ),
    ] {
        let err = refused(&bad);
        assert!(err.contains("drift_options"), "{bad}: {err}");
        passes(&good);
    }
}

/// The detectors' bytes in a group, against `max_state_bytes`, at the cap
/// and one byte past it: a KSWIN ring of `W` rows is `8 W + 48` bytes a
/// slot, and two targets are two slots.
#[test]
fn the_bytes_are_held_to_the_cap_at_the_call() {
    // 8 * 32762 + 48 = 262,144, the default cap exactly.
    passes(r#", "drift_kind": "kswin", "drift_options": {"window_rows": 32762}"#);
    let err = refused(r#", "drift_kind": "kswin", "drift_options": {"window_rows": 32763}"#);
    assert!(
        err.contains("262152 bytes in each group, past max_state_bytes of 262144"),
        "{err}"
    );
    passes(
        r#", "drift_kind": "kswin", "drift_options": {"window_rows": 32763, "max_state_bytes": 262152}"#,
    );
    let two = |w: u64| {
        serde_json::from_str::<Spec>(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y", "z"],
                "features": ["x"], "half_life": 10, "emit_drift": true, "drift_kind": "kswin",
                "drift_options": {{"window_rows": {w}, "max_state_bytes": 2000}}}}"#
        ))
        .unwrap()
        .check()
    };
    // Two slots of 8 * 119 + 48 = 1,000 bytes.
    assert!(two(119).is_ok());
    assert!(two(120).unwrap_err().contains("on each of 2 slots"));
    // ADWIN at its max_width under river's range: 1,976 bytes at a million
    // rows, 2,080 at the next level; its default, the window's range, keeps
    // each bucket's extent too, 3,848 bytes.
    passes(r#", "drift_kind": "adwin", "drift_options": {"range": 1, "max_state_bytes": 1976}"#);
    let err = refused(
        r#", "drift_kind": "adwin", "drift_options": {"range": 1, "max_state_bytes": 1975}"#,
    );
    assert!(err.contains("Lower max_width"), "{err}");
    passes(r#", "drift_kind": "adwin", "drift_options": {"max_state_bytes": 3848}"#);
    let err = refused(r#", "drift_kind": "adwin", "drift_options": {"max_state_bytes": 3847}"#);
    assert!(err.contains("Lower max_width"), "{err}");
}

/// A threshold is required with a clock where the kind sums over the clock,
/// and only there.
#[test]
fn a_clock_needs_a_threshold_only_for_the_clocked_kinds() {
    let clocked = |rest: &str| {
        serde_json::from_str::<Spec>(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y"],
                "features": ["x"], "half_life": 10, "clock": "t", "gap_cap": 100,
                "emit_drift": true{rest}}}"#
        ))
        .unwrap()
        .check()
    };
    for kind in ["page_hinkley", "cusum"] {
        let err = clocked(&format!(r#", "drift_kind": "{kind}""#)).unwrap_err();
        assert!(err.contains("drift_threshold must be set"), "{err}");
        clocked(&format!(
            r#", "drift_kind": "{kind}", "drift_threshold": 3"#
        ))
        .unwrap();
    }
    clocked(r#", "drift_kind": "adwin""#).unwrap();
    clocked(r#", "drift_kind": "eddm", "drift_options": {"error_above": 1}"#).unwrap();
}

/// What each kind builds, its defaults among them: a Page-Hinkley's cap is 4
/// and threshold 8 unless set; a CUSUM's `h` targets `false_alarm_rate = 1e-4`
/// (~8.05 at `drift_delta = 0.5`).
#[test]
fn each_kind_builds_its_detector() {
    let built = |rest: &str| {
        let mut s = spec(rest);
        s.check().unwrap();
        s.drift_detector().unwrap()
    };
    assert_eq!(
        built(""),
        DriftDetector::PageHinkley(rheon_core::PageHinkley::with_cap(0.5, 8.0, 4.0))
    );
    assert_eq!(
        built(r#", "drift_threshold": 20, "drift_options": {"cap": "inf"}"#),
        DriftDetector::PageHinkley(rheon_core::PageHinkley::new(0.5, 20.0))
    );
    let expected_cusum_h = rheon_core::cusum_threshold(1e-4, 0.5).unwrap();
    assert_eq!(
        built(r#", "drift_kind": "cusum""#),
        DriftDetector::Cusum(rheon_core::Cusum::with_autocorr_adjust(
            0.5,
            expected_cusum_h,
            true
        ))
    );
    assert_eq!(
        built(
            r#", "drift_kind": "cusum", "drift_delta": 1, "drift_threshold": 4, "drift_options": {"autocorr_adjust": false}"#
        ),
        DriftDetector::Cusum(rheon_core::Cusum::new(1.0, 4.0))
    );
    assert_eq!(
        built(r#", "drift_kind": "adwin""#),
        DriftDetector::Adwin(rheon_core::Adwin::new(rheon_core::AdwinCfg::default()))
    );
    assert_eq!(
        built(
            r#", "drift_kind": "adwin", "drift_options": {"delta": 0.01, "scan_every_rows": 4, "max_buckets": 3, "min_window_length": 2, "grace_period": 7, "max_width": 99, "restart": false, "range": 3}"#
        ),
        DriftDetector::Adwin(rheon_core::Adwin::new(rheon_core::AdwinCfg {
            delta: 0.01,
            clock: 4,
            max_buckets: 3,
            min_window_length: 2,
            grace_period: 7,
            max_width: 99,
            restart: false,
            range: rheon_core::AdwinRange::Fixed(3.0),
        }))
    );
    assert_eq!(
        built(
            r#", "drift_kind": "kswin", "drift_options": {"alpha": 0.01, "window_rows": 50, "stat_size": 10, "seed": 9, "restart": false}"#
        ),
        DriftDetector::Kswin(rheon_core::Kswin::new(rheon_core::KswinCfg {
            alpha: 0.01,
            window_size: 50,
            stat_size: 10,
            seed: 9,
            restart: false,
        }))
    );
    assert_eq!(
        built(r#", "drift_kind": "ddm", "drift_options": {"error_above": 2}"#),
        DriftDetector::Ddm(rheon_core::ErrorRate {
            error_above: 2.0,
            detector: rheon_core::Ddm::new(30, 3.0),
            in_sigma: false,
        })
    );
    assert_eq!(
        built(
            r#", "drift_kind": "ddm", "drift_options": {"error_above": 2, "warm_start": 5, "drift_sigmas": 2}"#
        ),
        DriftDetector::Ddm(rheon_core::ErrorRate {
            error_above: 2.0,
            detector: rheon_core::Ddm::new(5, 2.0),
            in_sigma: false,
        })
    );
    assert_eq!(
        built(
            r#", "drift_kind": "eddm", "drift_options": {"error_above": 2, "beta": 0.8, "warm_start": 4}"#
        ),
        DriftDetector::Eddm(rheon_core::ErrorRate {
            error_above: 2.0,
            detector: rheon_core::Eddm::new(4, 0.8),
            in_sigma: false,
        })
    );
    assert_eq!(
        built(r#", "drift_kind": "eddm", "drift_options": {"error_above": 2}"#),
        DriftDetector::Eddm(rheon_core::ErrorRate {
            error_above: 2.0,
            detector: rheon_core::Eddm::new(30, 0.9),
            in_sigma: false,
        })
    );
    assert_eq!(
        built(r#", "drift_kind": "ddm", "drift_options": {"error_above_sigma": 3}"#),
        DriftDetector::Ddm(rheon_core::ErrorRate {
            error_above: 3.0,
            detector: rheon_core::Ddm::new(30, 3.0),
            in_sigma: true,
        })
    );
    // A spec without the switch keeps none.
    let mut s: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"], "half_life": 10}"#,
    )
    .unwrap();
    s.check().unwrap();
    assert!(s.drift_detector().is_none());
}

/// A spec that names no kind writes no new key: its bytes are those it
/// had.
#[test]
fn a_spec_without_a_kind_writes_neither_key() {
    let mut s = spec("");
    s.check().unwrap();
    // The detector the bank resolved is pinned beside the spec's own keys
    // (`spec/pinned.rs`), not among them.
    assert_eq!(
        s.pinned.as_ref().and_then(|p| p.drift_kind.as_deref()),
        Some("page_hinkley")
    );
    s.pinned = None;
    let text = serde_json::to_string(&s).unwrap();
    assert!(
        !text.contains("drift_kind") && !text.contains("drift_options"),
        "{text}"
    );
    let mut s = spec(r#", "drift_kind": "adwin", "drift_options": {"scan_every_rows": 3}"#);
    s.check().unwrap();
    let text = serde_json::to_string(&s).unwrap();
    assert!(
        text.contains(r#""drift_options":{"scan_every_rows":3}"#),
        "{text}"
    );
}

/// A ring or a sample so large that its bytes, or twice the sample, pass
/// what a `u64` holds is refused, not wrapped into a small number that
/// passes the cap (review 2026-11-23, HAWKES-1: `window_size = 2^61` read
/// 48 bytes, and `stat_size = 2^63` doubled to 0).
#[test]
fn a_ring_past_what_its_bytes_can_count_is_refused() {
    for w in [1u64 << 61, 1 << 62, u64::MAX / 8 + 1, u64::MAX] {
        let err = refused(&format!(
            r#", "drift_kind": "kswin", "drift_options": {{"window_rows": {w}}}"#
        ));
        assert!(err.contains("past max_state_bytes"), "{w}: {err}");
    }
    let err = refused(
        r#", "drift_kind": "kswin", "drift_options": {"window_rows": 100, "stat_size": 9223372036854775808}"#,
    );
    assert!(err.contains("at least twice"), "{err}");
    assert_eq!(rheon_core::Kswin::state_bytes(usize::MAX), u64::MAX);
}

/// `range` builds ADWIN's range: river's 1 when left out, the number given,
/// or the window's (review 2026-11-23, DRIFT-1; the user, 2026-11-23: "Allow
/// both by parameter"); it is ADWIN's alone, and the window's form counts
/// each bucket's extent in the bytes.
#[test]
fn range_builds_adwins_range() {
    let built = |o: &str| {
        spec(&format!(
            r#", "drift_kind": "adwin", "drift_options": {{{o}}}"#
        ))
        .drift_detector()
        .unwrap()
    };
    let with = |range| {
        DriftDetector::Adwin(rheon_core::Adwin::new(rheon_core::AdwinCfg {
            range,
            ..Default::default()
        }))
    };
    // The window's range by default (review 584 M18-7); river's 1 by name.
    assert_eq!(built(""), with(rheon_core::AdwinRange::Window));
    assert_eq!(
        built(r#""range": 1"#),
        with(rheon_core::AdwinRange::Fixed(1.0))
    );
    assert_eq!(
        built(r#""range": 2.5"#),
        with(rheon_core::AdwinRange::Fixed(2.5))
    );
    assert_eq!(
        built(r#""range": "window""#),
        with(rheon_core::AdwinRange::Window)
    );
    let err = refused(r#", "drift_kind": "kswin", "drift_options": {"range": 2}"#);
    assert!(err.contains("range"), "{err}");
    let plain =
        spec(r#", "drift_kind": "adwin", "drift_options": {"range": 1}"#).drift_slot_bytes();
    let window =
        spec(r#", "drift_kind": "adwin", "drift_options": {"range": "window"}"#).drift_slot_bytes();
    assert!(
        window > plain && window < 2 * plain + 200,
        "{plain} {window}"
    );
}

/// Review 584, P3-14: inside one spec a word means one thing, so river's
/// three names the spec uses for another thing are refused naming the
/// spec's: `clock` (the clock column) is `scan_every_rows`, KSWIN's
/// `window_size` (a span of the clock) is `window_rows`, and DDM's
/// `drift_threshold` (Page-Hinkley's summed excess) is `drift_sigmas`.
#[test]
fn rivers_three_names_the_spec_uses_otherwise_are_refused_naming_ours() {
    for (kind, river, ours, value) in [
        ("adwin", "clock", "scan_every_rows", "4"),
        ("kswin", "window_size", "window_rows", "60"),
        ("ddm", "drift_threshold", "drift_sigmas", "3"),
    ] {
        let extra = if kind == "ddm" {
            r#""error_above": 1, "#
        } else {
            ""
        };
        let err = refused(&format!(
            r#", "drift_kind": "{kind}", "drift_options": {{{extra}"{river}": {value}}}"#
        ));
        assert!(
            err.contains(&format!("drift_options' {river} is river's name"))
                && err.contains(&format!("Give {ours} in its place")),
            "{err}"
        );
        passes(&format!(
            r#", "drift_kind": "{kind}", "drift_options": {{{extra}"{ours}": {value}}}"#
        ));
    }
}

/// DRF-06: KSWIN sizes `stat_size` and `window_rows` from `(alpha, min_effect_size)`,
/// validates `min_effect_size`, and refuses combining it with explicit `stat_size`
/// or non-KSWIN kinds.
#[test]
fn drf06_kswin_min_effect_size_sizing_and_refusals() {
    let built = |rest: &str| {
        let mut s = spec(rest);
        s.check().unwrap();
        s.drift_detector().unwrap()
    };
    // Default alpha=1e-4, D=0.32 -> stat_size=97, window_size=291.
    assert_eq!(
        built(r#", "drift_kind": "kswin""#),
        DriftDetector::Kswin(rheon_core::Kswin::new(rheon_core::KswinCfg {
            alpha: 1e-4,
            window_size: 291,
            stat_size: 97,
            seed: 0,
            restart: true,
        }))
    );
    // Scales automatically with false_alarm_rate and min_effect_size.
    let r_tight = rheon_core::kswin_stat_size(1e-5, 0.32);
    assert_eq!(
        built(r#", "drift_kind": "kswin", "drift_options": {"false_alarm_rate": 1e-5}"#),
        DriftDetector::Kswin(rheon_core::Kswin::new(rheon_core::KswinCfg {
            alpha: 1e-5,
            window_size: 3 * r_tight,
            stat_size: r_tight,
            seed: 0,
            restart: true,
        }))
    );
    let r_big_d = rheon_core::kswin_stat_size(1e-4, 0.5);
    assert_eq!(
        built(r#", "drift_kind": "kswin", "drift_options": {"min_effect_size": 0.5}"#),
        DriftDetector::Kswin(rheon_core::Kswin::new(rheon_core::KswinCfg {
            alpha: 1e-4,
            window_size: 3 * r_big_d,
            stat_size: r_big_d,
            seed: 0,
            restart: true,
        }))
    );
    // Refusals: out-of-domain, combined with stat_size, combined with too-small window_rows, non-KSWIN.
    for bad in ["0", "-0.1", "1", "1.5"] {
        let err = refused(&format!(
            r#", "drift_kind": "kswin", "drift_options": {{"min_effect_size": {bad}}}"#
        ));
        assert!(err.contains("min_effect_size"), "{bad}: {err}");
    }
    let err = refused(
        r#", "drift_kind": "kswin", "drift_options": {"min_effect_size": 0.32, "stat_size": 30}"#,
    );
    assert!(
        err.contains("min_effect_size") && err.contains("stat_size"),
        "{err}"
    );
    let err = refused(
        r#", "drift_kind": "kswin", "drift_options": {"min_effect_size": 0.32, "window_rows": 100}"#,
    );
    assert!(
        err.contains("window_rows") && err.contains("stat_size"),
        "{err}"
    );
    for kind in ["page_hinkley", "cusum", "adwin"] {
        let err = refused(&format!(
            r#", "drift_kind": "{kind}", "drift_options": {{"min_effect_size": 0.32}}"#
        ));
        assert!(err.contains("min_effect_size"), "{kind}: {err}");
    }
    // DRF-02: autocorr_adjust is CUSUM-only.
    for kind in ["page_hinkley", "kswin", "adwin"] {
        let err = refused(&format!(
            r#", "drift_kind": "{kind}", "drift_options": {{"autocorr_adjust": true}}"#
        ));
        assert!(err.contains("autocorr_adjust"), "{kind}: {err}");
    }
}
