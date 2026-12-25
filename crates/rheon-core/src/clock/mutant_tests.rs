//! The clock's decays, stamps, wire checks and steps, each held at both
//! sides of its condition (the survivors of a mutation sweep, 2026-12-24).

use std::cmp::Ordering;

use super::*;

/// Whether a decay forgets: a finite half-life or a `lam` below 1.
#[test]
fn a_decay_decays_when_it_forgets() {
    assert!(Decay::Halflife(5.0).decays());
    assert!(!Decay::Halflife(f64::INFINITY).decays());
    assert!(Decay::Lam(0.9).decays());
    assert!(!Decay::Lam(1.0).decays());
}

/// The portable factor is the factor, with no decay under an infinite
/// half-life whatever the step, `lam` itself for a step of 1 and 1 for none.
#[test]
fn the_portable_factor_is_the_factor() {
    let never = Decay::Halflife(f64::INFINITY);
    assert_eq!(never.portable_factor(f64::INFINITY), 1.0);
    let lam = Decay::Lam(0.5);
    for (d, want) in [(0.0, 1.0), (1.0, 0.5), (2.0, 0.25), (3.0, 0.125)] {
        assert_eq!(lam.portable_factor(d), want, "step {d}");
        assert_eq!(lam.factor(d), want, "step {d}");
    }
}

/// What a step back does: skipped where the policy skips, restarting where
/// it resets.
#[test]
fn a_step_back_policy_skips_and_resets_as_it_says() {
    use OnClockReset::*;
    for (policy, skips, resets) in [
        (Error, false, false),
        (ResetState, false, true),
        (Skip, true, false),
        (SkipOrReset, true, true),
    ] {
        assert_eq!(
            (policy.skips(), policy.resets()),
            (skips, resets),
            "{policy:?}"
        );
    }
}

/// A float stamp's difference is of the raw values less the removed time:
/// `(10 − 3) − (4 − 1) = 4`.
#[test]
fn a_float_stamps_span_and_age_subtract_the_removed_time() {
    let (now, older) = (Stamp::Raw(10.0, 3.0), Stamp::Raw(4.0, 1.0));
    assert_eq!(now.cmp_span(older, 4.0), Ordering::Equal);
    assert_eq!(now.cmp_span(older, 3.5), Ordering::Greater);
    assert_eq!(now.since(older), 4.0);
    // Integer stamps: `(9 − 2) + (0.75 − 0.25) = 7.5`, compared as integers.
    let (now, older) = (Stamp::Int(9, 0.75), Stamp::Int(2, 0.25));
    assert_eq!(now.cmp_span(older, 7.5), Ordering::Equal);
    assert_eq!(now.cmp_span(older, 7.0), Ordering::Greater);
    assert_eq!(now.cmp_span(older, 8.0), Ordering::Less);
}

/// An integer stamp's age is the whole difference beside its fractions':
/// `(9 − 2) + (0.75 − 0.25) = 7.5`; a float and an integer stamp differ as
/// their clock values do.
#[test]
fn a_stamps_age_takes_each_part_of_its_form() {
    assert_eq!(Stamp::Int(9, 0.75).since(Stamp::Int(2, 0.25)), 7.5);
    assert_eq!(Stamp::Raw(10.0, 1.0).since(Stamp::Int(3, 0.5)), 5.5);
    assert_eq!(Stamp::Int(12, 0.25).since(Stamp::Raw(4.0, 1.0)), 9.25);
}

/// A stamp is finite when its floating parts are, an integer stamp's
/// fraction also within one unit.
#[test]
fn a_stamp_is_finite_when_its_floating_parts_are() {
    let inf = f64::INFINITY;
    for (stamp, want) in [
        (Stamp::Ns(i128::MAX), true),
        (Stamp::Raw(1.0, 2.0), true),
        (Stamp::Raw(inf, 0.0), false),
        (Stamp::Raw(0.0, inf), false),
        (Stamp::Raw(f64::NAN, 0.0), false),
        (Stamp::Int(1, 0.5), true),
        (Stamp::Int(1, 1.0), true),
        (Stamp::Int(1, -1.0), true),
        (Stamp::Int(1, 1.5), false),
        (Stamp::Int(1, inf), false),
        (Stamp::Int(1, f64::NAN), false),
    ] {
        assert_eq!(stamp.is_finite(), want, "{stamp:?}");
    }
}

/// Exact amounts compare the whole parts' difference against the
/// fractions': `1.5` is past `0.9`, `1.1` short of `1.3`.
#[test]
fn exact_amounts_compare_by_their_value() {
    let t = |whole, frac| Ticks { whole, frac };
    assert_eq!(t(1, 0.5).cmp(t(0, 0.9)), Ordering::Greater);
    assert_eq!(t(1, 0.1).cmp(t(1, 0.3)), Ordering::Less);
    assert_eq!(t(2, 0.25).cmp(t(2, 0.25)), Ordering::Equal);
}

/// A clock state's last row is one the drain has passed: before the clock it
/// was drained to and not equal to it, or absent.
#[test]
fn a_last_row_is_before_the_drained_clock() {
    let with = |prev: Option<f64>, last: Option<f64>| {
        ClockState::try_from(ClockStateWire {
            prev_clock: prev.map(ClockValue::F64),
            prev_session: None,
            pending: 0.0,
            started: true,
            skipped_elapsed: 0.0,
            exact: None,
            pending_int: Ticks::default(),
            last_row: last.map(|v| Box::new(ClockValue::F64(v))),
        })
    };
    assert_eq!(
        with(Some(5.0), Some(3.0)).unwrap().last_row_clock(),
        Some(ClockValue::F64(3.0))
    );
    assert_eq!(
        with(Some(5.0), None).unwrap().last_row_clock(),
        Some(ClockValue::F64(5.0))
    );
    assert!(with(Some(5.0), Some(5.0)).is_err(), "the clock itself");
    assert!(with(Some(5.0), Some(7.0)).is_err(), "past the clock");
    assert!(with(None, Some(3.0)).is_err(), "no clock");
}

/// The accessors read the exact clock's removed times and rows, 0 before
/// any.
#[test]
fn the_removed_times_and_rows_are_the_exact_clocks() {
    let empty = ClockState::new();
    assert_eq!(empty.removed_times(), (0.0, 0.0));
    assert_eq!(empty.row_count(), 0);
    // A gap cap of 2 on a clock that steps 10 removes 8 from the decayed
    // clock and nothing from the elapsed clock.
    let cfg = ClockCfg {
        gap_cap: 2.0,
        ..Default::default()
    };
    let caps = ExactCaps::default();
    let mut c = ClockState::new();
    c.advance_stamped(&cfg, &caps, Some(ClockValue::F64(0.0)), None, true);
    c.advance_stamped(&cfg, &caps, Some(ClockValue::F64(10.0)), None, true);
    assert_eq!(c.removed_times(), (8.0, 0.0));
    assert_eq!(c.row_count(), 2);
}

/// A drain moves the clock the next row is measured from and is no row: the
/// last row's clock stays, a repeat at the same clock changes nothing, and a
/// row scored at the drained clock is a row stepped through.
#[test]
fn a_drain_keeps_the_last_rows_clock() {
    let cfg = ClockCfg {
        gap_cap: 50.0,
        ..Default::default()
    };
    let caps = ExactCaps::default();
    let mut c = ClockState::new();
    c.advance_stamped(&cfg, &caps, Some(ClockValue::F64(10.0)), None, true);
    c.advance_clock_skipped(&cfg, &caps, ClockValue::F64(40.0));
    assert_eq!(c.last_clock(), Some(ClockValue::F64(40.0)));
    assert_eq!(c.last_row_clock(), Some(ClockValue::F64(10.0)));
    let after = c.clone();
    c.advance_clock_skipped(&cfg, &caps, ClockValue::F64(40.0));
    assert_eq!(c, after, "the same clock");
    c.advance_scoring(&cfg, Some(ClockValue::F64(40.0)), None);
    assert_eq!(c.last_row_clock(), Some(ClockValue::F64(40.0)));
}

/// Skipping no rows changes nothing and caps nothing, under a cap below 1.
#[test]
fn skipping_no_rows_on_a_row_count_clock_caps_nothing() {
    let cfg = ClockCfg {
        gap_cap: 0.5,
        ..Default::default()
    };
    let mut c = ClockState::new();
    c.advance_stamped(&cfg, &ExactCaps::default(), None, None, true);
    let (capped, stamp) = c.advance_rows_skipped(&cfg, 0);
    assert!(!capped);
    assert!(stamp.is_some());
    assert!(c.advance_rows_skipped(&cfg, 1).0);
}

/// A plain step forward ends at 1e308, taken as it is there.
#[test]
fn a_plain_step_forward_goes_to_1e308() {
    let cfg = ClockCfg {
        gap_cap: f64::INFINITY,
        ..Default::default()
    };
    let mut c = ClockState::new();
    c.advance(&cfg, Some(ClockValue::F64(0.0)), None, true);
    let step = c.plain_forward(Some(ClockValue::F64(1e308)), None, true);
    assert_eq!(step.map(|s| s.0), Some(1e308));
    let past = f64::from_bits(1e308f64.to_bits() + 1);
    assert!(
        c.plain_forward(Some(ClockValue::F64(past)), None, true)
            .is_none()
    );
}

/// A clock that stood where another did, to the bit, takes the other's step
/// as decided; one that stood elsewhere takes its own.
#[test]
fn a_clock_at_the_same_place_takes_the_others_step() {
    let cfg = ClockCfg {
        gap_cap: f64::INFINITY,
        ..Default::default()
    };
    let at = |v: ClockValue| {
        let mut c = ClockState::new();
        c.advance(&cfg, Some(v), None, true);
        c
    };
    // A step no clock here would take itself, so taking it shows that it was
    // the other's.
    let theirs = PlainStep(123.0);
    for (here, there, next, own) in [
        (
            ClockValue::F64(5.0),
            ClockValue::F64(5.0),
            ClockValue::F64(8.0),
            None,
        ),
        (
            ClockValue::Ns(5),
            ClockValue::Ns(5),
            ClockValue::Ns(3_000_000_005),
            None,
        ),
        (
            ClockValue::F64(5.0),
            ClockValue::F64(4.0),
            ClockValue::F64(8.0),
            Some(PlainStep(3.0)),
        ),
        (
            ClockValue::Ns(5),
            ClockValue::Ns(4),
            ClockValue::Ns(3_000_000_005),
            Some(PlainStep(3.0)),
        ),
    ] {
        let got = at(here).plain_forward_after(&at(there), theirs, Some(next), None, true);
        let want = own.unwrap_or(theirs);
        assert_eq!(got.map(|s| s.0), Some(want.0), "{here:?} {there:?}");
    }
}

/// An unclocked-stamp learned row that steps forward within a session takes
/// the short cut; a scored row does not.
#[test]
fn a_learned_row_takes_the_unstamped_short_cut() {
    let cfg = ClockCfg {
        gap_cap: 10.0,
        ..Default::default()
    };
    let mut c = ClockState::new();
    c.advance(&cfg, Some(ClockValue::F64(0.0)), None, true);
    let count = || UNSTAMPED_SHORT_CUTS.with(std::cell::Cell::get);
    let before = count();
    c.advance(&cfg, Some(ClockValue::F64(1.0)), None, true);
    assert_eq!(count(), before + 1);
    c.advance_scoring(&cfg, Some(ClockValue::F64(2.0)), None);
    assert_eq!(count(), before + 1);
}

/// An integer clock's exact stamps: a session change past the gap cap
/// removes what the cap cut, whether the row is learned or skipped.
#[test]
fn an_integer_clocks_capped_session_change_removes_what_was_cut() {
    let cfg = ClockCfg {
        gap_cap: 10.0,
        ..Default::default()
    };
    let caps = ExactCaps::default();
    let mut c = ClockState::new();
    c.advance_stamped(&cfg, &caps, Some(ClockValue::I64(0)), Some(1), true);
    // Skipped: 100 units past a session change, 90 of them cut by the cap.
    c.advance_stamped(&cfg, &caps, Some(ClockValue::I64(100)), Some(2), false);
    assert_eq!(
        c.pending_int,
        Ticks {
            whole: 10,
            frac: 0.0
        }
    );
    assert_eq!(c.exact.as_ref().unwrap().removed_int.to_f64(), 90.0);
    let adv = c.advance_stamped(&cfg, &caps, Some(ClockValue::I64(101)), Some(2), true);
    // The model sees the cap of 10 for this row's fold of 10 + 1.
    assert_eq!(adv.stamp, Some(Stamp::Int(101 - 91, 0.0)));
}

/// An integer clock's elapsed stamp counts each step whole and exactly: a
/// step past a double's integers, and a step back across a session, which
/// counts the session's gap.
#[test]
fn an_integer_clocks_elapsed_stamp_counts_the_time_that_passed() {
    let caps = ExactCaps::default();
    let cfg = ClockCfg {
        gap_cap: f64::INFINITY,
        ..Default::default()
    };
    let big = (1i64 << 60) + 3;
    let mut c = ClockState::new();
    c.advance_stamped(&cfg, &caps, Some(ClockValue::I64(0)), None, true);
    let adv = c.advance_stamped(&cfg, &caps, Some(ClockValue::I64(big)), None, true);
    assert_eq!(adv.elapsed_stamp, Some(Stamp::Int(i128::from(big), 0.0)));
    let cfg = ClockCfg {
        session_gap: Some(SessionGap::Gap(5.0)),
        ..cfg
    };
    let mut c = ClockState::new();
    c.advance_stamped(&cfg, &caps, Some(ClockValue::I64(100)), Some(1), true);
    let adv = c.advance_stamped(&cfg, &caps, Some(ClockValue::I64(50)), Some(2), true);
    // 100, then the gap of 5 the session counts.
    assert_eq!(adv.elapsed_stamp, Some(Stamp::Int(105, 0.0)));
}
