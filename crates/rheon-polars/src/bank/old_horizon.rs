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
//! A schema-73 state, written by development builds on both sides of
//! `horizon_span`, was told apart by what it held; no release carried 73,
//! and since task 791 such a state is refused by its number, so the pin is
//! decided by the number alone: every state of 72 or earlier was saved
//! without the horizon on the clock, and every later one with it.
//!
//! The calibration read `2 * embargo` on the clock from 2.1.0 (schema 72)
//! on, so a state whose calibration was saved reading the clock (its
//! accumulator holds the clock form) is not pinned: `horizon_span = 0` would
//! take that horizon from it too. A release before 2.1.0 read no horizon in
//! the calibration either, so its state is pinned like any other. A state
//! whose calibration reads the clock keeps the horizon its
//! calibration reads, and the readers it moved start their forms on the
//! clock empty at the load ([`restarted`]; rule 5's sixty-fifth exception): the
//! breaks' long-run factor and clock ring, Breusch and Pagan's and RESET's
//! sandwiches and Ljung and Box's lag sums, and the robust sandwich's lags
//! on the clock; every other sum goes on. ARCH LM, White and Spiegelhalter
//! have no form under a horizon and would reject an exact fit in the one
//! they were saved in, so such a state's drop their sums and their fields
//! are null from the load on ([`Spec::independence_withheld`]). A new bank
//! refuses the combination (`new_bank`), whose message says it of a loaded
//! state too, with the way out.

use rheon_core::SCHEMA_VERSION;

use crate::span::{Duration, Span};
use crate::spec::Spec;
use crate::stream::StreamState;

/// The last schema at which every state of such a spec was saved without
/// the horizon on the clock.
const BEFORE_CLOCK_HORIZON: u32 = 72;

const _: () = assert!(SCHEMA_VERSION > BEFORE_CLOCK_HORIZON);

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

/// The readers whose form the horizon on the clock moved, switched on.
fn moved_readers(spec: &Spec) -> Vec<&'static str> {
    [
        (spec.breaks_clock().is_some(), "emit_breaks"),
        // Ljung and Box's lags are withheld under any horizon on the clock,
        // one whose bandwidth is past the largest double too.
        (spec.ljung_box_withheld(), "emit_specification"),
        (spec.robust_se_bandwidth().is_some(), "emit_robust_se"),
        (spec.emit_arch_lm, "emit_arch_lm"),
        (spec.emit_white, "emit_white"),
        (spec.emit_spiegelhalter, "emit_spiegelhalter"),
    ]
    .into_iter()
    .filter_map(|(on, name)| on.then_some(name))
    .collect()
}

/// Whether the calibration of a spec that reads the clock was saved
/// reading it: a group's calibration holds the clock's accumulator, or,
/// with no group to tell, the schema is the first release's that read it
/// (2.1.0's, 72). A release before read no horizon in the calibration
/// either, and such a state takes the pin like any other.
fn calibration_on_clock(groups: Option<&[(crate::GroupKey, StreamState)]>, schema: u32) -> bool {
    match groups {
        Some(gs) if !gs.is_empty() => gs.iter().any(|(_, st)| {
            st.persisted
                .checks
                .iter()
                .any(crate::checks::Checks::holds_calibration_clock)
        }),
        _ => schema >= BEFORE_CLOCK_HORIZON,
    }
}

/// Whether a spec can carry the pin: its horizon defaults to the embargo,
/// a reader it moved is on, the calibration one of them where it was saved
/// before it read the clock, and no calibration was saved reading it.
fn pinnable(spec: &Spec, groups: Option<&[(crate::GroupKey, StreamState)]>, schema: u32) -> bool {
    let calibration = spec.uses_calibration_clock_hac();
    horizon_from_embargo(spec)
        && (calibration || !moved_readers(spec).is_empty())
        && !(calibration && calibration_on_clock(groups, schema))
}

/// Whether a spec keeps its horizon on the clock for its calibration: its
/// horizon defaults to the embargo, the calibration reads the clock and
/// was saved reading it, and a reader it moved is on.
fn kept_for_calibration(
    spec: &Spec,
    groups: Option<&[(crate::GroupKey, StreamState)]>,
    schema: u32,
) -> bool {
    horizon_from_embargo(spec)
        && spec.uses_calibration_clock_hac()
        && calibration_on_clock(groups, schema)
        && !moved_readers(spec).is_empty()
}

/// Which of the file's specs, saved without the horizon on the clock, keep
/// it for their calibration: each group's moved readers are given their
/// forms on the clock, empty ([`crate::checks::Checks::adopt_clock_forms`]).
/// ARCH LM's, White's and Spiegelhalter's sums, which no horizon carries,
/// are dropped there.
pub(super) fn restarted(
    specs: &[Spec],
    states: &[Vec<(crate::GroupKey, StreamState)>],
    schema: u32,
) -> Vec<bool> {
    specs
        .iter()
        .enumerate()
        .map(|(si, spec)| {
            let groups = states.get(si).map(Vec::as_slice);
            kept_for_calibration(spec, groups, schema) && saved_without(schema)
        })
        .collect()
}

/// What a spec whose moved readers restarted on the clock is told.
pub(super) fn restart_notice(spec: &Spec) -> String {
    let readers: Vec<&str> = [
        (spec.breaks_clock().is_some(), "the breaks' long-run factor"),
        (
            spec.specification_clock().is_some(),
            "Breusch and Pagan's and RESET's variances and Ljung and Box's lags",
        ),
        (spec.robust_se_bandwidth().is_some(), "se_coef_hac's lags"),
    ]
    .into_iter()
    .filter_map(|(on, what)| on.then_some(what))
    .collect();
    let withheld: Vec<&str> = [
        (spec.emit_arch_lm, "arch_lm"),
        (spec.emit_white, "white"),
        (spec.emit_spiegelhalter, "spiegelhalter"),
    ]
    .into_iter()
    .filter_map(|(on, what)| on.then_some(what))
    .collect();
    let mut moved = Vec::new();
    if !readers.is_empty() {
        moved.push(format!(
            "these start from the load, empty, on the clock: {}",
            readers.join(", ")
        ));
    }
    if !withheld.is_empty() {
        moved.push(format!(
            "every {} value is null from the load on, since a look-ahead target's residuals \
             share the shocks of the rows inside the horizon and the test would reject an \
             exact fit",
            withheld.join(" and ")
        ));
    }
    format!(
        "spec {:?}: the state was saved when a clock with an embargo gave the diagnostics no \
         horizon, but its calibration read the embargo as the target's horizon, so it goes on \
         under that horizon, as this version reads it for every diagnostic: {}, and every other \
         sum goes on as saved.",
        spec.name,
        moved.join("; ")
    )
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

/// Whether a state of `schema` was saved without the horizon on the
/// clock: every one a release wrote before 2.2.0 (the schemas between,
/// 73 and 74, are refused by their number).
fn saved_without(schema: u32) -> bool {
    schema <= BEFORE_CLOCK_HORIZON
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
            let groups = states.get(si).map(Vec::as_slice);
            let pinned = pinnable(spec, groups, schema) && saved_without(schema);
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
            // A calibration on the clock pinned with its file (one saved
            // before it read the clock) is given it as the rest are.
            if is_zero(saved)
                && horizon_from_embargo(g)
                && (g.uses_calibration_clock_hac() || !moved_readers(g).is_empty())
            {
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
    let mut readers = moved_readers(&unpinned);
    if unpinned.uses_calibration_clock_hac() {
        readers.insert(0, "emit_calibration");
    }
    format!(
        "spec {:?}: the state goes on with horizon_span=0, no horizon on the clock, as it was \
         saved: a state saved before {} read embargo as the target's horizon on the clock holds \
         none. To read the horizon, give horizon_span (or leave it out, for embargo's) in a new \
         bank and fit it on the input.",
        spec.name,
        readers.join(", ")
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

    /// The calibration alone is a moved reader until 2.1.0 (schema 72), the
    /// first release whose calibration read the embargo on the clock: a
    /// state 2.0.0 (67) saved with it and no other reader holds its lags in
    /// rows, and was refused as damaged.
    #[test]
    fn a_calibration_alone_is_pinned_before_it_read_the_clock() {
        let alone = [spec(r#", "emit_calibration": true"#)];
        for (schema, want) in [(61, true), (67, true), (BEFORE_CLOCK_HORIZON, false)] {
            let mut s = alone.clone();
            assert_eq!(pin(&mut s, &[], schema), [want], "{schema}");
            assert_eq!(is_zero(s[0].horizon_span.as_ref()), want, "{schema}");
        }
        let mut file = alone.clone();
        pin(&mut file, &[], 67);
        let (given, held) = align(&alone, &file);
        assert_eq!((given.as_slice(), held), (file.as_slice(), vec![true]));
        assert!(notice(&file[0]).contains("before emit_calibration read embargo"));
        // The caller's own spec stays as it is where the file has no pin.
        assert_eq!(align(&alone, &alone).1, [false]);
    }

    /// An embargo whose double is past the largest double has no bandwidth,
    /// and withholds Ljung and Box's lags all the same.
    #[test]
    fn an_embargo_with_no_finite_bandwidth_pins_the_specification_tests() {
        for embargo in ["8e307", "9.5e307"] {
            let text = format!(
                r#"{{"name": "s", "model": {{"type": "ewridge"}}, "targets": ["y"], "features": ["x0"], "clock": "t", "half_life": 6.0, "gap_cap": 50.0, "embargo": {embargo}, "emit_specification": true}}"#
            );
            let mut s: [Spec; 1] = [serde_json::from_str(&text).unwrap()];
            assert_eq!(s[0].specification_clock().is_some(), embargo == "8e307");
            assert_eq!(pin(&mut s, &[], 72), [true], "{embargo}");
        }
    }

    #[test]
    fn a_calibration_on_the_clock_keeps_the_horizon() {
        let base = r#", "emit_calibration": true, "emit_breaks": true, "emit_robust_se": true"#;
        let s = [spec(base)];
        // With no group to tell, 2.1.0's schema read the clock; one before
        // did not, and is pinned.
        assert_eq!(restarted(&s, &[], BEFORE_CLOCK_HORIZON), vec![true]);
        assert_eq!(pin(&mut s.clone(), &[], BEFORE_CLOCK_HORIZON), [false]);
        assert_eq!(restarted(&s, &[], 67), vec![false]);
        assert_eq!(pin(&mut s.clone(), &[], 67), [true]);
        assert_eq!(restarted(&s, &[], SCHEMA_VERSION), vec![false]);
        // The calibration alone moved nothing.
        assert_eq!(
            restarted(
                &[spec(r#", "emit_calibration": true"#)],
                &[],
                BEFORE_CLOCK_HORIZON
            ),
            vec![false]
        );
        let arch = [spec(&format!(r#"{base}, "emit_arch_lm": true"#))];
        assert_eq!(restarted(&arch, &[], BEFORE_CLOCK_HORIZON), vec![true]);
        assert_eq!(restarted(&arch, &[], 67), vec![false]);
        let restart = "these start from the load, empty, on the clock: the breaks' long-run \
                       factor, se_coef_hac's lags";
        let said = restart_notice(&s[0]);
        assert!(said.contains(&format!("diagnostic: {restart}, and every")));
        assert!(!said.contains("null"), "{said}");
        let said = restart_notice(&arch[0]);
        assert!(said.contains(&format!(
            "diagnostic: {restart}; every arch_lm value is null"
        )));
        // The tests alone, with no reader that restarts.
        let alone = spec(r#", "emit_calibration": true, "emit_arch_lm": true, "emit_white": true"#);
        assert_eq!(
            restarted(std::slice::from_ref(&alone), &[], BEFORE_CLOCK_HORIZON),
            vec![true]
        );
        let said = restart_notice(&alone);
        assert!(
            said.contains("diagnostic: every arch_lm and white value is null from the load on")
        );
    }

    /// The readers' forms on the clock a set takes at the load are exactly
    /// a fresh set's of the spec, and the rest is the set as saved: a set
    /// saved before (the readers with no horizon, the calibration on the
    /// clock) becomes, accumulator by accumulator, the spec's fresh set.
    #[test]
    fn the_adopted_forms_are_a_fresh_sets() {
        use crate::checks::Checks;
        let full = spec(
            r#", "emit_calibration": true, "emit_breaks": true, "emit_specification": true, "emit_robust_se": true"#,
        );
        let mut none = full.clone();
        none.horizon_span = Some(Span::Units(0.0));
        none.emit_calibration = false;
        let fresh = Checks::new(&full, 2);
        let mut old = Checks::new(&none, 2);
        assert!(!old.holds_clock_forms() && fresh.holds_clock_forms());
        old.calibration.clone_from(&fresh.calibration);
        assert_ne!(old, fresh);
        old.adopt_clock_forms(&full);
        assert_eq!(old, fresh);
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
