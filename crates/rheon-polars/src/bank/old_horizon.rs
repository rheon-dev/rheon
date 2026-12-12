//! A state saved before the diagnostics read a clocked `embargo` as the
//! target's horizon (review 2026-12-11, HSP-01).
//!
//! On a spec with a clock, an `embargo` and no `horizon_rows`, every
//! release to 2.1.0 (schema 72), and schema 73 before `horizon_span`, read
//! the horizon as 0: the breaks, the specification tests and the robust
//! sandwich kept no form on the clock, and `emit_arch_lm`, `emit_white` and
//! `emit_spiegelhalter` were accepted. Read with the embargo as its horizon
//! such a state does not fit its spec's accumulators. The load pins the
//! horizon the state was saved under, `horizon_span = 0`, and says so: the
//! state goes on to the bit as it would have, and a re-save writes the pin.
//! No definition moves, so nothing restarts.
//!
//! A schema-73 state written after `horizon_span` holds the clock forms,
//! so at 73 the pin is decided by what the state holds, not its number.
//!
//! The calibration read `2 * embargo` on the clock before and after, so a
//! spec whose calibration reads the clock is not pinned: `horizon_span = 0`
//! would take that horizon from it too.

use rheon_core::SCHEMA_VERSION;

use crate::span::{Duration, Span};
use crate::spec::Spec;
use crate::stream::StreamState;

/// The last schema at which every state of such a spec was saved without
/// the horizon on the clock.
const BEFORE_CLOCK_HORIZON: u32 = 72;

/// The schema at which some were and some were not: decided by shape.
const MIXED: u32 = 73;

const _: () = assert!(SCHEMA_VERSION > MIXED);

/// A clock, an `embargo` above 0 and no horizon given: the spec whose
/// horizon on the clock defaults to its embargo.
fn horizon_from_embargo(spec: &Spec) -> bool {
    spec.clock.is_some()
        && spec.horizon_rows.is_none()
        && spec.horizon_span.is_none()
        && spec
            .embargo
            .as_ref()
            .is_some_and(|e| e.value().is_finite() && e.value() > 0.0)
}

/// The readers refused under a horizon on the clock, which a state saved
/// before it could hold.
fn independence_readers(spec: &Spec) -> bool {
    spec.emit_arch_lm || spec.emit_white || spec.emit_spiegelhalter
}

/// The readers whose form the horizon on the clock moved, switched on.
fn moved_readers(spec: &Spec) -> Vec<&'static str> {
    [
        (spec.breaks_clock().is_some(), "emit_breaks"),
        (spec.specification_clock().is_some(), "emit_specification"),
        (spec.robust_se_bandwidth().is_some(), "emit_robust_se"),
        (spec.emit_arch_lm, "emit_arch_lm"),
        (spec.emit_white, "emit_white"),
        (spec.emit_spiegelhalter, "emit_spiegelhalter"),
    ]
    .into_iter()
    .filter_map(|(on, name)| on.then_some(name))
    .collect()
}

/// Whether a spec can carry the pin: its horizon defaults to the embargo,
/// a reader it moved is on, and the calibration does not read the clock.
fn pinnable(spec: &Spec) -> bool {
    horizon_from_embargo(spec)
        && !moved_readers(spec).is_empty()
        && !spec.uses_calibration_clock_hac()
}

/// `0` in the embargo's own kind: a duration on a temporal clock.
fn zero_like(embargo: Option<&Span>) -> Span {
    match embargo {
        Some(Span::Duration(_)) => Span::Duration(Duration {
            text: "0s".into(),
            nanos: 0,
        }),
        _ => Span::Units(0.0),
    }
}

fn is_zero(s: Option<&Span>) -> bool {
    s.is_some_and(|s| s.value() == 0.0)
}

/// Whether a state of `schema` of `spec`'s groups was saved without the
/// horizon on the clock.
fn saved_without(
    spec: &Spec,
    groups: Option<&[(crate::GroupKey, StreamState)]>,
    schema: u32,
) -> bool {
    if schema <= BEFORE_CLOCK_HORIZON {
        return true;
    }
    if schema > MIXED {
        return false;
    }
    // A spec after `horizon_span` refuses these under the embargo.
    if independence_readers(spec) {
        return true;
    }
    groups.is_some_and(|gs| {
        gs.iter().any(|(_, st)| {
            let checks = &st.persisted.checks;
            checks
                .iter()
                .any(crate::checks::Checks::holds_horizon_readers)
                && !checks.iter().any(crate::checks::Checks::holds_clock_forms)
        })
    })
}

/// Pin `horizon_span = 0` on each of the file's specs saved without the
/// horizon on the clock; which were pinned, by spec.
pub(super) fn pin(
    specs: &mut [Spec],
    states: &[Vec<(crate::GroupKey, StreamState)>],
    schema: u32,
) -> Vec<bool> {
    specs
        .iter_mut()
        .enumerate()
        .map(|(si, spec)| {
            let pinned =
                pinnable(spec) && saved_without(spec, states.get(si).map(Vec::as_slice), schema);
            if pinned {
                spec.horizon_span = Some(zero_like(spec.embargo.as_ref()));
            }
            pinned
        })
        .collect()
}

/// The caller's specs, each given the file's `horizon_span = 0` where the
/// caller left the horizon to the embargo: a state that goes on without a
/// horizon on the clock is resumed by the same spec that wrote it, before
/// and after its first re-save. Which were given it, by spec.
pub(super) fn align(given: &[Spec], file: &[Spec]) -> (Vec<Spec>, Vec<bool>) {
    given
        .iter()
        .enumerate()
        .map(|(si, g)| {
            let saved = file.get(si).and_then(|f| f.horizon_span.as_ref());
            if is_zero(saved) && pinnable(g) {
                let mut g = g.clone();
                g.horizon_span = saved.cloned();
                (g, true)
            } else {
                (g.clone(), false)
            }
        })
        .unzip()
}

/// What a spec that goes on without the horizon on the clock is told.
pub(super) fn notice(spec: &Spec) -> String {
    let mut unpinned = spec.clone();
    unpinned.horizon_span = None;
    format!(
        "spec {:?}: the state goes on with horizon_span=0, no horizon on the clock, as it was \
         saved: a state saved before {} read embargo as the target's horizon on the clock holds \
         none. To read the horizon, give horizon_span (or leave it out, for embargo's) in a new \
         bank and fit it on the input.",
        spec.name,
        moved_readers(&unpinned).join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(extra: &str) -> Spec {
        let text = format!(
            r#"{{"name": "s", "model": {{"type": "ewridge"}}, "targets": ["y"], "features": ["x0"], "clock": "t", "half_life": 6.0, "gap_cap": 50.0, "embargo": 1.5{extra}}}"#
        );
        serde_json::from_str(&text).unwrap()
    }

    #[test]
    fn a_schema_up_to_72_pins_a_moved_reader_by_its_number() {
        for (extra, want) in [
            (r#", "emit_breaks": true"#, true),
            (r#", "emit_specification": true"#, true),
            (r#", "emit_robust_se": true"#, true),
            (r#", "emit_arch_lm": true"#, true),
            (r#", "emit_white": true"#, true),
            // Lags of rows: no form on the clock to move.
            (r#", "emit_robust_se": true, "robust_se_lags": 2"#, false),
            // The calibration read the embargo before as since.
            (r#", "emit_calibration": true"#, false),
            (r#", "emit_calibration": true, "emit_breaks": true"#, false),
            ("", false),
            (r#", "emit_breaks": true, "horizon_rows": 2"#, false),
            (r#", "emit_breaks": true, "horizon_span": 2.0"#, false),
        ] {
            for schema in [61, BEFORE_CLOCK_HORIZON] {
                let mut s = [spec(extra)];
                assert_eq!(pin(&mut s, &[], schema), [want], "{extra} at {schema}");
                assert_eq!(is_zero(s[0].horizon_span.as_ref()), want, "{extra}");
            }
            let mut s = [spec(extra)];
            assert_eq!(pin(&mut s, &[], SCHEMA_VERSION), [false], "{extra}");
        }
    }

    #[test]
    fn at_73_the_independence_readers_pin_and_no_groups_do_not() {
        let mut s = [spec(r#", "emit_arch_lm": true"#)];
        assert_eq!(pin(&mut s, &[], MIXED), [true]);
        let mut s = [spec(r#", "emit_breaks": true"#)];
        assert_eq!(pin(&mut s, &[vec![]], MIXED), [false]);
    }

    #[test]
    fn a_temporal_embargo_is_pinned_at_a_duration() {
        let mut s: Spec = serde_json::from_str(
            r#"{"name": "s", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0"], "clock": "ts", "half_life": "6s", "gap_cap": "1m", "embargo": "1500ms", "emit_breaks": true}"#,
        )
        .unwrap();
        let mut one = [s.clone()];
        pin(&mut one, &[], BEFORE_CLOCK_HORIZON);
        assert!(matches!(&one[0].horizon_span, Some(Span::Duration(d)) if d.nanos == 0));
        // The caller's spec takes the file's pin; a spec that gives its own
        // horizon does not.
        let (aligned, given) = align(std::slice::from_ref(&s), &one);
        assert_eq!(
            (aligned[0].horizon_span.clone(), given),
            (one[0].horizon_span.clone(), vec![true])
        );
        s.horizon_span = Some(Span::Units(2.0));
        let (aligned, given) = align(std::slice::from_ref(&s), &one);
        assert_eq!(
            (aligned[0].horizon_span.clone(), given),
            (s.horizon_span.clone(), vec![false])
        );
        assert!(notice(&one[0]).contains("emit_breaks read embargo"));
    }
}
