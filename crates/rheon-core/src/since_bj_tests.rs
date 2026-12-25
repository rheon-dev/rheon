//! Batch BJ: what `Since` and `back_by` answer that the other tests did not
//! hold.

use super::*;

/// A model reads the stamp of the row it last stepped (`ewridge` notes the
/// newest learned row by it) and the stamp handed for the next one (it reads
/// ahead to it). The handed stamp waits until the step, which makes it the
/// last row's; a row stepped without one has neither.
#[test]
fn the_pending_and_the_last_stepped_stamps_are_read_back() {
    let mut since = Since::default();
    assert_eq!(since.last_stamp(), None);
    assert_eq!(since.next_stamp(), None);
    since.stamp_next(Stamp::Ns(4_000_000));
    assert_eq!(since.next_stamp(), Some(Stamp::Ns(4_000_000)), "pending");
    assert_eq!(since.last_stamp(), None, "not stepped yet");
    since.step(0.0);
    assert_eq!(since.next_stamp(), None, "taken by the step");
    assert_eq!(since.last_stamp(), Some(Stamp::Ns(4_000_000)));
    since.stamp_next(Stamp::Raw(3.5, 1.0));
    assert_eq!(since.next_stamp(), Some(Stamp::Raw(3.5, 1.0)));
    assert_eq!(since.last_stamp(), Some(Stamp::Ns(4_000_000)));
    since.step(1.0);
    assert_eq!(since.last_stamp(), Some(Stamp::Raw(3.5, 1.0)));
    since.step(1.0);
    assert_eq!(since.last_stamp(), None, "a row with no stamp");
}

/// An integer stamp moved back by a step with no finite value (an integer
/// clock's whole units cannot hold one) is the number that subtraction
/// gives: an infinite step ago is at minus infinity, and a step of minus
/// infinity (a read ahead) at plus infinity.
#[test]
fn an_integer_stamp_moved_back_by_an_infinite_step_is_that_number() {
    let at = Stamp::Int(5, 0.5);
    assert_eq!(
        back_by(at, f64::INFINITY),
        Stamp::Raw(f64::NEG_INFINITY, 0.0)
    );
    assert_eq!(
        back_by(at, f64::NEG_INFINITY),
        Stamp::Raw(f64::INFINITY, 0.0)
    );
}
