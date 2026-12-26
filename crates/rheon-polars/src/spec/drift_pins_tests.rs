//! The detector settings a new spec pins: each kind's defaults as
//! [`DriftOptions`] documents them.

use super::*;
use crate::Spec;
use crate::spec::pinned::Era;

fn pinned(kind: &str, era: Era) -> DriftOptions {
    let mut s: Spec = serde_json::from_str(&format!(
        r#"{{"name": "p", "model": {{"type": "ewridge"}}, "targets": ["y"],
            "features": ["x0"], "half_life": 40.0, "emit_drift": true,
            "drift_kind": "{kind}"}}"#
    ))
    .unwrap();
    s.pin(era);
    s.pins()
        .and_then(|p| p.drift_options.clone())
        .unwrap_or_default()
}

/// ADWIN: confidence 0.002, a scan every 32 rows, 5 buckets a level, parts
/// of at least 5 rows, a first scan after 10, a million rows at most, the
/// window's own range, and a start again after a flag.
#[test]
fn an_adwin_spec_pins_every_setting_of_the_detector() {
    let want = DriftOptions {
        delta: Some(0.002),
        scan_every_rows: Some(32),
        max_buckets: Some(5),
        min_window_length: Some(5),
        grace_period: Some(10),
        max_width: Some(1_000_000),
        range: Some(RangeOption::Named("window".into())),
        restart: Some(true),
        ..DriftOptions::default()
    };
    assert_eq!(pinned("adwin", Era::Current), want);
}

/// KSWIN: level 0.0001, 97 rows a sample in a ring of 291, seed 0, and a
/// start again after a flag.
#[test]
fn a_kswin_spec_pins_every_setting_of_the_detector() {
    let want = DriftOptions {
        alpha: Some(1e-4),
        window_rows: Some(291),
        stat_size: Some(97),
        seed: Some(0),
        restart: Some(true),
        ..DriftOptions::default()
    };
    assert_eq!(pinned("kswin", Era::Current), want);
}

/// Page-Hinkley's cap of 4, CUSUM's scaling by the autocorrelation, and
/// DDM's and EDDM's 30 rows before a flag, at 3 standard deviations and a
/// ratio of 0.9.
#[test]
fn the_other_detectors_pin_their_own_settings() {
    let none = DriftOptions::default;
    assert_eq!(
        pinned("page_hinkley", Era::Current),
        DriftOptions {
            cap: Some(Num(4.0)),
            ..none()
        }
    );
    assert_eq!(
        pinned("cusum", Era::Current),
        DriftOptions {
            autocorr_adjust: Some(true),
            ..none()
        }
    );
    assert_eq!(
        pinned("ddm", Era::Current),
        DriftOptions {
            warm_start: Some(30),
            drift_sigmas: Some(3.0),
            ..none()
        }
    );
    assert_eq!(
        pinned("eddm", Era::Current),
        DriftOptions {
            warm_start: Some(30),
            beta: Some(0.9),
            ..none()
        }
    );
}

/// A state of 2.1.0 goes on with the KSWIN it was saved under, which took
/// river's defaults: level 0.005, 30 rows a sample in a ring of 100.
#[test]
fn a_released_kswin_spec_pins_rivers_defaults() {
    let want = DriftOptions {
        alpha: Some(0.005),
        window_rows: Some(100),
        stat_size: Some(30),
        seed: Some(0),
        restart: Some(true),
        ..DriftOptions::default()
    };
    assert_eq!(pinned("kswin", Era::Released), want);
}
