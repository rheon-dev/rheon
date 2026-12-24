//! The sliding sketch's heap, what it says an insert would leave, and the
//! shape it holds a loaded state to.

use super::*;

/// A heap keeps the entries that have gone stale until it is past one and a
/// half a live entry and the slack, and is rebuilt only then: so rebuilds
/// are at least half the live entries' pushes apart.
#[test]
fn a_sliding_heap_keeps_stale_entries_up_to_its_bound() {
    let mut h: SlidingHll<u64> = SlidingHll::new(12);
    let mut s = 1u64;
    for k in 0..1_000u64 {
        h.add_key(k, s);
        s += 1;
    }
    let live = h.live_entries();
    let slack = HLL_HEAP_SLACK as usize;
    assert!(live > 4 * slack, "{live}");
    // The same keys again, each at a later stamp: each takes its register's
    // place from an earlier node, whose heap entry goes stale.
    let mut most = 0.0f64;
    for _ in 0..10 {
        for k in 0..1_000u64 {
            h.add_key(k, s);
            s += 1;
            let now = h.live_entries();
            assert!(
                h.heap_len() <= now + now / 2 + slack,
                "{} of {now}",
                h.heap_len()
            );
            most = most.max(h.heap_len() as f64 / now as f64);
        }
    }
    assert!(most > 1.25, "{most}");
}

/// What an insert would leave live, asked before it: the count after the
/// expired entries are trimmed and the row added, over rows with repeated
/// keys and stamps.
#[test]
fn the_entries_after_an_insert_are_those_it_leaves() {
    let window = 40;
    let mut h: SlidingHll<u64> = SlidingHll::new(4);
    let mut z = 7u64;
    let mut stamp = 1u64;
    for row in 0..600 {
        z = splitmix64(z);
        stamp += z % 3;
        let key = (z >> 8) % 64;
        let expired = |s: u64| s + window <= stamp;
        let said = h.entries_after(Some((key, stamp)), expired);
        h.trim(expired);
        h.add_key(key, stamp);
        assert_eq!(said, h.live_entries(), "row {row}, key {key} at {stamp}");
    }
}

/// A sketch's shape: each rank from 1 to `65 - p`, each stamp valid and
/// taken, and as many nodes as live entries, all of them reached.
#[test]
fn a_sliding_sketch_of_another_shape_is_refused() {
    let p = 8u8;
    let mut h: SlidingHll<u64> = SlidingHll::new(p);
    h.add_key(1, 5);
    let ok = |h: &SlidingHll<u64>| h.has_shape(p, |s| s <= 9);
    assert!(ok(&h));
    let at = h.heads.iter().copied().find(|&i| i != NONE).unwrap() as usize;
    let with = |change: &dyn Fn(&mut SlidingHll<u64>)| {
        let mut m = h.clone();
        change(&mut m);
        ok(&m)
    };
    assert!(with(&|m| m.nodes[at].rank = 65 - p));
    assert!(!with(&|m| m.nodes[at].rank = 66 - p));
    assert!(!with(&|m| m.nodes[at].rank = 0));
    // A stamp that is not valid (0 rows), and one the caller refuses.
    assert!(!with(&|m| m.nodes[at].stamp = 0));
    assert!(!with(&|m| m.nodes[at].stamp = 10));
    // A node no register reaches, and a live count of more than are reached.
    let orphan = h.nodes[at];
    assert!(!with(&|m| m.nodes.push(orphan)));
    assert!(!with(&|m| {
        m.nodes.push(orphan);
        m.live_entries += 1;
    }));
    assert!(!with(&|m| m.live_entries += 1));
}
