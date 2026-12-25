//! What a wrapper reports of its members' replacements.

use super::*;

/// The count of drift replacements is given where the configuration asks for
/// it.
#[test]
fn the_replacements_are_reported_where_asked() {
    let counts = |on| {
        counts_extra(on, 3).map(|e| match e {
            Extra::Counts { counts } => counts,
            _ => unreachable!("counts"),
        })
    };
    assert_eq!(counts(true), Some(vec![3.0]));
    assert_eq!(counts(false), None);
}
