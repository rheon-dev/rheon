//! The undo log of a chunk's increments, below the run.

use super::*;

fn group(key: &str, prev: f64) -> IncrState {
    IncrState {
        key: Some(key.to_string()),
        prev: vec![prev],
        prev_ns: vec![None],
        prev_int: vec![None],
        session: None,
        clock: None,
        rows: Vec::new(),
    }
}

/// A chunk that went through leaves its log in place for its buffers; the
/// next chunk's `begin` forgets it, so that a group the first saved is
/// saved again for the second, and taking the second back puts the second's
/// state back, not the first's.
#[test]
fn the_next_chunk_begins_with_the_log_of_the_one_before_forgotten() {
    let mut state = vec![group("a", 1.0), group("b", 2.0)];
    let mut index: HashMap<String, usize> = [("a".to_string(), 0), ("b".to_string(), 1)].into();
    let (mut null, mut clock) = (None, None);
    let mut undo = IncrUndo::default();
    // The first chunk saves both groups, changes them, and is kept.
    undo.begin(2, null, clock);
    undo.save(&state, 0);
    undo.save(&state, 1);
    assert_eq!((undo.used, undo.seen.clone()), (2, vec![true, true]));
    state[0].prev[0] = 5.0;
    state[1].prev[0] = 6.0;
    // The second begins: nothing of the first is in its log.
    undo.begin(2, null, clock);
    assert_eq!((undo.used, undo.seen.clone()), (0, vec![false, false]));
    undo.save(&state, 0);
    assert_eq!(undo.used, 1, "group 0 is saved again");
    state[0].prev[0] = 7.0;
    state[1].prev[0] = 8.0;
    undo.restore(&mut state, &mut index, &mut null, &mut clock);
    assert_eq!(state[0].prev[0], 5.0, "the second chunk's own state");
    assert_eq!(state[1].prev[0], 8.0, "a group the chunk did not save");
}
