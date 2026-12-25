//! The bytes a wrapper reserves for its members, and the draw streams it gives
//! them ([`reserved_by`], [`held_at_shares`], [`at_share`], [`members_of`]),
//! over a member whose reservation, refit and stream are stated outright, so
//! each answer is the definition worked by hand.

use super::{EnsembleMember, at_share, held_at_shares, members_of, reserved_by};
use crate::model::Step;

/// A member that reserves `own` bytes, refits from `refit` bytes (0: no
/// refit), and may still wait for that refit.
#[derive(Debug, Clone, PartialEq)]
struct Stated {
    own: u64,
    refit: u64,
    waits: bool,
    stream: Option<u64>,
}

impl Stated {
    fn new(own: u64, refit: u64, waits: bool) -> Self {
        Self {
            own,
            refit,
            waits,
            stream: Some(0),
        }
    }
}

impl EnsembleMember for Stated {
    fn member_n_features(&self) -> usize {
        1
    }

    fn member_n_targets(&self) -> usize {
        1
    }

    fn member_n_outputs(&self) -> usize {
        1
    }

    fn member_predict_into(&self, _x: &[f64], _d_clock: f64, _out: &mut Step) {}

    fn member_step_into(
        &mut self,
        _x: &[f64],
        _y: &[Option<f64>],
        _d_clock: f64,
        _weight: f64,
        _out: &mut Step,
    ) {
    }

    fn member_set_state_cap(&mut self, _cap: Option<u64>) -> Result<(), String> {
        Ok(())
    }

    fn member_state_bytes(&self) -> u64 {
        self.own
    }

    fn member_refit_bytes(&self) -> u64 {
        self.refit
    }

    fn member_refit_waits(&self) -> bool {
        self.waits
    }

    fn member_stream(&self) -> Option<u64> {
        self.stream
    }

    fn member_set_stream(&mut self, stream: u64) {
        self.stream = Some(stream);
    }
}

/// A member counts at the larger of its own bytes and its refit's only where
/// its base refits and a fresh copy may hold that: the member still waits for
/// its first rows, or a drift may replace it. Over a base that does not refit
/// (0 bytes) it counts at its own, whatever else holds.
#[test]
fn a_member_counts_at_its_refits_bytes_only_where_it_may_still_hold_them() {
    let template = Stated::new(10, 100, true);
    for (waits, replaced, want) in [
        (false, false, 10),
        (true, false, 100),
        (false, true, 100),
        (true, true, 100),
    ] {
        let members = [Stated::new(10, 100, waits)];
        assert_eq!(
            reserved_by(&template, &members, replaced),
            want,
            "waits {waits}, replaced {replaced}"
        );
    }
    // Its own bytes past the refit's: the larger of the two.
    let members = [Stated::new(150, 100, true)];
    assert_eq!(reserved_by(&template, &members, false), 150);
    // No refit: its own, waiting and replaced alike.
    let plain = Stated::new(10, 0, true);
    let members = [Stated::new(10, 0, true)];
    assert_eq!(reserved_by(&plain, &members, true), 10);
}

/// The members' counts are summed, each on its own terms, and stop at the
/// largest `u64` rather than wrap.
#[test]
fn the_members_reservations_are_summed_each_on_its_own_terms() {
    let template = Stated::new(10, 100, true);
    let members = [Stated::new(10, 100, true), Stated::new(20, 100, false)];
    assert_eq!(reserved_by(&template, &members, false), 100 + 20);
    assert_eq!(reserved_by(&template, &members, true), 100 + 100);
    let most = [Stated::new(u64::MAX, 0, false), Stated::new(1, 0, false)];
    let none = Stated::new(1, 0, false);
    assert_eq!(reserved_by(&none, &most, false), u64::MAX);
}

/// A wrapper of `n` members under `cap`, each allowed `share`, stands at
/// `cap − n·share + n·bytes` for members of `bytes`: under the cap with a
/// member inside its share, at it with one exactly there, past it with one
/// past it, and never below zero before the members' bytes are added.
#[test]
fn a_wrapper_stands_past_its_cap_exactly_where_a_member_is_past_its_share() {
    assert_eq!(at_share(3, 1000, 100, 70), 700 + 210);
    assert_eq!(at_share(3, 1000, 100, 100), 1000);
    assert_eq!(at_share(3, 1000, 100, 101), 1003);
    assert_eq!(at_share(3, 100, 100, 70), 210, "shares past the cap");
    assert_eq!(at_share(3, u64::MAX, 100, u64::MAX), u64::MAX);
}

/// The state is read at the size of the largest member, since any member may
/// reach it and each stops at its own share.
#[test]
fn the_state_is_read_at_the_size_of_the_largest_member() {
    let members = [
        Stated::new(40, 0, false),
        Stated::new(70, 0, false),
        Stated::new(10, 0, false),
    ];
    assert_eq!(held_at_shares(&members, 1000, 100), 700 + 3 * 70);
    let past = [Stated::new(40, 0, false), Stated::new(130, 0, false)];
    assert_eq!(held_at_shares(&past, 1000, 100), 800 + 2 * 130);
    let none: [Stated; 0] = [];
    assert_eq!(held_at_shares(&none, 1000, 100), 1000);
}

/// Member `i` draws from child stream `i + 1`, the template keeping the
/// base's own stream 0, which nothing in a wrapper draws from; the rest of
/// each member is the template's.
#[test]
fn each_member_draws_from_a_stream_of_its_own_after_the_templates() {
    let template = Stated::new(10, 100, true);
    let members = members_of(&template, 3);
    let streams: Vec<_> = members.iter().map(|m| m.stream).collect();
    assert_eq!(streams, [Some(1), Some(2), Some(3)]);
    assert_eq!(template.stream, Some(0));
    for m in &members {
        assert_eq!((m.own, m.refit, m.waits), (10, 100, true));
    }
    assert!(members_of(&template, 0).is_empty());
}
