//! The held rows' clock as a restarted instance reads it (the survivors of a
//! mutation sweep, batch CF).

use super::{held_as_read, held_since_restart};

/// A restarted instance leaves out the part of the held clock a fresh bank
/// would not have seen, and reads none where no row is held.
#[test]
fn a_restarted_instance_reads_the_held_clock_less_the_cut() {
    assert_eq!(held_since_restart(10.0, Some(3.0)), 7.0);
    assert_eq!(held_since_restart(10.0, Some(0.0)), 10.0);
    assert_eq!(held_since_restart(10.0, None), 0.0);
}

/// An instance not restarted, or a row that keeps no cut, reads the held clock
/// whole; a restarted one the row's cut, or the row's own where it is the
/// first held.
#[test]
fn the_held_clock_is_read_whole_until_a_restart() {
    let cut = Some(3.0);
    assert_eq!(held_as_read(10.0, false, Some(&cut), Some(2.0)), 10.0);
    assert_eq!(held_as_read(10.0, true, None, Some(2.0)), 10.0);
    assert_eq!(held_as_read(10.0, true, Some(&cut), Some(2.0)), 7.0);
    assert_eq!(held_as_read(10.0, true, Some(&None), Some(2.0)), 8.0);
    assert_eq!(held_as_read(10.0, true, Some(&None), None), 0.0);
}
