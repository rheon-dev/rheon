//! A state saved before the diagnostics read a clocked `embargo` as the
//! target's horizon (review 2026-12-11, HSP-01): every release to 2.1.0
//! (schema 72), and schema 73 before `horizon_span`, read the horizon of a
//! spec with a clock, an `embargo` and no `horizon_rows` as 0, so its
//! breaks, specification and robust-SE accumulators hold no clock form,
//! and its `emit_arch_lm` / `emit_white` were accepted. Read today with
//! the embargo as its horizon, such a state was refused as damaged.
//!
//! The load pins the horizon it was saved under, `horizon_span = 0`, says
//! so, and the state goes on to the bit as one saved under that pin does,
//! re-saving stably. No definition changes, so no exception of rule 5 is
//! needed. A state whose accumulators hold the clock forms (the current
//! set's `bank_horizon_span`; `v73/`'s too, until task 791) is not pinned, nor is a clocked
//! embargo with no reader the horizon moved (`bank_calibration_clock_embargo`).
use super::*;
use rheon_codec::BankFiles;

/// The specs a state of schema 73 or earlier holds: a clock, an `embargo`,
/// no horizon given, and the readers the horizon on the clock moved.
const OLD: &[&str] = &[
    r#"{"name": "oh_num", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 6.0, "gap_cap": 50.0, "weight": "w", "min_weight": 0.0, "min_settled_frac": 0.0, "max_error_inflation": "inf", "embargo": 1.5, "emit_breaks": true, "emit_specification": true, "emit_robust_se": true, "coef_every": 0}"#,
    r#"{"name": "oh_ts", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "ts", "half_life": "6s", "gap_cap": "1m", "weight": "w", "min_weight": 0.0, "min_settled_frac": 0.0, "max_error_inflation": "inf", "embargo": "1500ms", "emit_breaks": true, "emit_specification": true, "emit_robust_se": true, "coef_every": 0}"#,
    r#"{"name": "oh_arch", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 6.0, "gap_cap": 50.0, "weight": "w", "min_weight": 0.0, "min_settled_frac": 0.0, "max_error_inflation": "inf", "embargo": 1.5, "emit_arch_lm": true, "emit_white": true, "coef_every": 0}"#,
];

fn parse(texts: &[&str]) -> Vec<Spec> {
    texts
        .iter()
        .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
        .collect()
}

/// [`OLD`] as the caller writes it today: no horizon given.
fn old_specs() -> Vec<Spec> {
    parse(OLD)
}

/// [`OLD`] under the pin the load gives it: `horizon_span = 0`, a duration
/// where the clock is temporal.
fn pinned_specs() -> Vec<Spec> {
    old_specs()
        .into_iter()
        .map(|mut s| {
            let zero = if s.clock.as_deref() == Some("ts") {
                r#""0s""#
            } else {
                "0.0"
            };
            s.horizon_span = Some(serde_json::from_str(zero).unwrap());
            s
        })
        .collect()
}

/// `bytes` with each spec's `horizon_span` dropped, `edit` applied to each
/// spec's map, and the version set to `schema`, sealed again: the file a
/// build before the horizon on the clock wrote of the same state.
fn as_written_at(
    bytes: &[u8],
    schema: u32,
    edit: impl Fn(&mut Vec<(rmpv::Value, rmpv::Value)>),
) -> Vec<u8> {
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let rmpv::Value::Map(m) = &mut v else {
        panic!("a bank file is a map")
    };
    let mut dropped = 0;
    for (k, val) in m.iter_mut() {
        match (k.as_str(), val) {
            (Some("version"), val) => *val = rmpv::Value::from(schema),
            (Some("specs"), rmpv::Value::Array(specs)) => {
                for spec in specs {
                    let rmpv::Value::Map(s) = spec else {
                        panic!("a spec is a map")
                    };
                    let before = s.len();
                    s.retain(|(k, _)| k.as_str() != Some("horizon_span"));
                    dropped += before - s.len();
                    edit(s);
                }
            }
            _ => {}
        }
    }
    assert_eq!(dropped, OLD.len(), "every spec was saved under the pin");
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rheon_polars::reseal(&out)
}

/// The state after the first part, saved under the pin, and the rest.
fn saved_pinned() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = Bank::new(pinned_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn pin_notices(bank: &mut Bank) -> Vec<String> {
    bank.take_notices()
        .into_iter()
        .filter(|n| n.contains("goes on with horizon_span=0"))
        .collect()
}

/// A state of schema 72 (2.1.0's), written before the horizon on the
/// clock, loads (73, which these tests stamped until task 791, is refused),
/// with the caller's spec or the file's, under the pin; says so once a
/// spec; goes on to the bit as the same state saved under the pin does;
/// re-saves its bytes; and what it saves loads back to the same bytes.
#[test]
fn a_state_from_before_the_clock_horizon_goes_on_without_one() {
    let (pinned, rest) = saved_pinned();
    let old = as_written_at(&pinned, 72, |_| {});
    let (want_again, want_frames) = bank_run_of(&pinned_specs(), &pinned, &rest).unwrap();
    for given in [None, Some(old_specs()), Some(pinned_specs())] {
        let what = format!(
            "given {:?}",
            given.as_ref().map(|g| g[0].horizon_span.clone())
        );
        let mut bank = Bank::load_bytes(&old, given.as_deref())
            .unwrap_or_else(|e| panic!("{what}: refused: {e}"));
        for s in bank.specs() {
            assert!(
                s.horizon_span.as_ref().is_some_and(|h| h.value() == 0.0),
                "{what}: spec {:?} is not pinned",
                s.name
            );
        }
        let notices = pin_notices(&mut bank);
        assert_eq!(notices.len(), OLD.len(), "{what}: {notices:?}");
        for (n, s) in notices.iter().zip(OLD) {
            let name = &serde_json::from_str::<Spec>(s).unwrap().name;
            assert!(n.contains(&format!("{name:?}")), "{what}: {n}");
        }
        let again = bank.save_bytes().unwrap();
        assert!(
            again == want_again,
            "{what}: the re-saved bytes are not the pin's"
        );
        let cols = bank.fit_predict(&rest).unwrap();
        let out = DataFrame::new(rest.height(), cols).unwrap();
        same(&what, &out, &want_frames[0].1, 0.0);
        // The re-saved state holds the pin: it loads back, under the
        // caller's spec too, and saves the same bytes.
        let saved = bank.save_bytes().unwrap();
        for given in [None, Some(old_specs())] {
            let back = Bank::load_bytes(&saved, given.as_deref())
                .unwrap_or_else(|e| panic!("{what}: the re-saved state is refused: {e}"));
            assert!(back.save_bytes().unwrap() == saved, "{what}: not stable");
        }
    }
}

/// The pin is by what the state holds, not by its schema: a state whose
/// accumulators hold the clock forms -- this build's `bank_horizon_span`,
/// and any kept set's that holds the case (`v73/`'s, written after the
/// horizon on the clock, until task 791) -- is not pinned, and says
/// nothing.
#[test]
fn a_state_holding_the_clock_forms_is_not_pinned() {
    let mut kept: Vec<(String, Vec<u8>)> = previous_sets()
        .into_iter()
        .flat_map(|(schema, set)| set.iter().map(move |f| (schema, f)))
        .filter(|(_, f)| f.name == "bank_horizon_span")
        .map(|(schema, f)| (format!("v{schema}/{}", f.name), unhex(f.state)))
        .collect();
    kept.push(("this build's".into(), extra::horizon_span_first().0));
    let specs = extra::horizon_span_specs();
    for (what, bytes) in kept {
        let mut bank = Bank::load_bytes(&bytes, Some(&specs))
            .unwrap_or_else(|e| panic!("{what}: refused: {e}"));
        let spans = |s: &[Spec]| s.iter().map(|s| s.horizon_span.clone()).collect::<Vec<_>>();
        assert_eq!(spans(bank.specs()), spans(&specs), "{what}");
        assert!(pin_notices(&mut bank).is_empty(), "{what}");
    }
    // And a fresh state of the old specs a new bank takes (not ARCH LM
    // or White under the embargo), written by this build.
    let df = frame();
    let mut bank = Bank::new(old_specs()[..2].to_vec()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    let mut back = Bank::load_bytes(&bank.save_bytes().unwrap(), None).unwrap();
    assert!(back.specs().iter().all(|s| s.horizon_span.is_none()));
    assert!(pin_notices(&mut back).is_empty());
}

/// A clocked `embargo` with no reader the horizon moved is not pinned at
/// any schema: `bank_calibration_clock_embargo`'s calibration read the
/// embargo before the horizon on the clock as since, and its kept sets
/// (from 72) and the current one load under the spec as written.
#[test]
fn a_clocked_embargo_without_the_moved_readers_loads_unchanged() {
    let specs = extra::calibration_clock_embargo_specs();
    let mut kept: Vec<(String, Vec<u8>)> = previous_sets()
        .into_iter()
        .flat_map(|(schema, set)| set.iter().map(move |f| (schema, f)))
        .filter(|(_, f)| f.name == "bank_calibration_clock_embargo")
        .map(|(schema, f)| (format!("v{schema}/{}", f.name), unhex(f.state)))
        .collect();
    assert!(
        kept.iter().any(|(w, _)| w.starts_with("v72/")),
        "v72/ keeps it"
    );
    kept.push((
        "this build's".into(),
        extra::calibration_clock_embargo_first().0,
    ));
    for (what, bytes) in kept {
        for given in [None, Some(specs.clone())] {
            let mut bank = Bank::load_bytes(&bytes, given.as_deref())
                .unwrap_or_else(|e| panic!("{what}: refused: {e}"));
            assert!(
                bank.specs().iter().all(|s| s.horizon_span.is_none()),
                "{what}"
            );
            assert!(pin_notices(&mut bank).is_empty(), "{what}");
        }
    }
}

/// The pin excuses nothing else: a state of 72 whose robust sandwich is
/// shaped for other lags than its spec reads is still refused as damaged.
#[test]
fn a_mis_shaped_set_is_still_damaged_under_the_pin() {
    let (pinned, _) = saved_pinned();
    let old = as_written_at(&pinned, 72, |s| {
        let robust = s
            .iter()
            .any(|(k, v)| k.as_str() == Some("emit_robust_se") && v.as_bool() == Some(true));
        if !robust {
            return;
        }
        match s
            .iter_mut()
            .find(|(k, _)| k.as_str() == Some("robust_se_lags"))
        {
            Some((_, v)) => *v = rmpv::Value::from(2u32),
            None => s.push(("robust_se_lags".into(), rmpv::Value::from(2u32))),
        }
    });
    let e = Bank::load_bytes(&old, None)
        .err()
        .expect("a mis-shaped set loads");
    assert!(
        e.contains("it is damaged, since its residual diagnostics"),
        "{e}"
    );
}
