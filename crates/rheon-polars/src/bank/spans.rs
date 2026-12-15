//! Where a group's spans end in a chunk: the order check of `group_close =
//! "monotone"` and the bounds of every close rule that splits a group's
//! rows (`"session"`, and the rules of `closes.rs`).

use super::*;

/// Refuse a chunk whose group keys are not in non-decreasing order, or
/// whose first key is below what this spec has already closed past
/// (docs/ENHANCEMENTS.md E54).
///
/// This is what makes interleaving an *error* rather than a wrong answer:
/// [`group_indices`] partitions by first appearance, so the rows of `A, B,
/// A` would be gathered into one run per key and the close would emit `A`
/// while its later rows were still to come. The check runs before any model
/// is touched, beside `check_clock`, so a refused chunk leaves the bank as
/// it was.
///
/// `slot` is scratch: the group each row belongs to, so the walk compares
/// two `GroupKey`s rather than re-reading the column.
pub(super) fn check_monotone(
    spec: &Spec,
    groups: &Groups<'_>,
    n: usize,
    integer: bool,
    text: bool,
    high_water: Option<&GroupKey>,
    rows: &crate::arrow::InputRows,
) -> PolarsResult<()> {
    use std::cmp::Ordering::*;
    if groups.is_empty() {
        return Ok(());
    }
    // Only a monotone close reads the keys as `GroupKey`s.
    let keys = groups.owned_keys();
    if let Some(g) = keys.iter().position(|k| k.as_str().is_none()) {
        polars_bail!(ComputeError:
            "spec {:?}: row {} (counting from 0) has a null group key, but group_close = \
             \"monotone\" closes groups in the order of their keys, and a null has no place in \
             that order. Give every row a group key, or set group_close = \"session\" with a \
             session column (session=) whose changes close each group.",
            spec.name, rows.at(groups.rows(g)[0])
        );
    }
    let mut slot = vec![usize::MAX; n];
    for gi in 0..groups.len() {
        for &r in groups.rows(gi) {
            slot[r] = gi;
        }
    }
    let mut prev = usize::MAX;
    for (r, &gi) in slot.iter().enumerate() {
        if gi == usize::MAX {
            continue;
        }
        if prev != usize::MAX && gi != prev && key_cmp(&keys[gi], &keys[prev], integer) == Less {
            let column = spec.group.as_deref().unwrap_or("");
            // Polars sorts an integer or a text column in the order the
            // keys are compared in; any other column's keys are compared as
            // their text, which its own sort does not follow.
            let sort = if integer || text {
                format!("Sort the rows by {column:?}, which Polars sorts in that order")
            } else {
                format!(
                    "Cast {column:?} to Int64, where every key is a whole number, or to String, \
                     and sort the rows by it"
                )
            };
            polars_bail!(ComputeError:
                "spec {:?}: row {} (counting from 0) has group {} after group {}, but \
                 group_close = \"monotone\" needs the keys in ascending order, as numbers for an \
                 integer column and as text otherwise. {sort}, or set group_close = \"session\" with \
                 a session column (session=).",
                spec.name, rows.at(r), keys[gi], keys[prev]
            );
        }
        prev = gi;
    }
    if let Some(hw) = high_water {
        // A mark stored under one dtype and read under another is a
        // different key: `"10"` orders after `"9"` as an integer and before
        // it as a string, so the mark would let through exactly the groups
        // it exists to refuse.
        if integer && hw.as_str().is_none_or(|k| k.parse::<i128>().is_err()) {
            polars_bail!(ComputeError:
                "spec {:?}: the largest group key the saved state has read is {}, which is not an \
                 integer, but group column {:?} is, so the state was saved with a group column \
                 of another type. Cast the group column back to the type the state was saved \
                 with, or rebuild the state from its input.",
                spec.name, hw, spec.group.as_deref().unwrap_or("")
            );
        }
        // The first key of the chunk is the smallest, the walk above having
        // passed; anything below the mark belongs to a group this bank has
        // already emitted and dropped.
        if key_cmp(&keys[0], hw, integer) == Less {
            polars_bail!(ComputeError:
                "spec {:?}: row {} (counting from 0) has group {}, below group {}, the largest the \
                 bank has read, and group_close = \"monotone\" never takes a group below that. \
                 Remove the rows whose group is below {}, or sort the rows by the group column \
                 before the bank's first call.",
                spec.name, rows.at(groups.rows(0)[0]), keys[0], hw, hw
            );
        }
    }
    Ok(())
}

/// Where this stream's spans end in the chunk: the bank's close rules'
/// ends ([`Stream::close_bounds`], `closes.rs`) and, under `group_close =
/// "session"` (E54), each row at which the session value changes. Each is
/// the first row of a new span, so the span before it closes there; a
/// close past the group's last row ends the chunk's last span.
///
/// A session boundary is read from the session hashes the columns already
/// carry and the stream's own last hash, in row order: a boundary is a
/// property of two consecutive rows that count in the clock, which is what
/// makes the split chunk-invariant. A row of weight 0 counts in no session
/// rule (hard rule 9): it is never a boundary, nor the row the next one is
/// compared with, as the stream's clock, which holds the last such row's
/// session across a chunk's end, never steps on it. It is scored inside the
/// span it falls in, as a fresh stream where its session differs
/// (`Weightless::Fresh`). Read from every row, such a row split the span
/// twice in one chunk and once where a chunk ended after it (PLAN 539).
/// After a close of another rule the stream is fresh, and holds no session
/// for the next row to differ from.
pub(super) fn segments(
    stream: &Stream,
    spec: &Spec,
    session: Option<&[u64]>,
    weight: Option<&[f64]>,
    idx: &[usize],
    base: usize,
) -> Vec<CloseBound> {
    let closes: &[CloseBound] = stream.close_bounds.as_deref().map_or(&[], Vec::as_slice);
    let Some(sess) = session.filter(|_| spec.closes_on_session()) else {
        return closes.to_vec();
    };
    let mut prev = stream.persisted.clock.prev_session();
    let mut bounds = Vec::with_capacity(closes.len());
    let mut next = 0;
    for (ri, &row) in idx.iter().enumerate() {
        while closes.get(next).is_some_and(|b| b.pos == ri) {
            bounds.push(closes[next]);
            next += 1;
            prev = None;
        }
        if weight.is_some_and(|w| w[base + ri] == 0.0) {
            continue;
        }
        let h = sess[base + ri];
        if prev.is_some_and(|p| p != h) {
            bounds.push(CloseBound {
                pos: ri,
                at: row,
                give_up: None,
            });
        }
        prev = Some(h);
    }
    bounds.extend_from_slice(&closes[next..]);
    bounds
}

/// The places of [`segments`] that start a span with rows: the form the
/// pre-passes and `coef`'s row read.
pub(super) fn starts(bounds: &[CloseBound], n: usize) -> Vec<usize> {
    bounds.iter().map(|b| b.pos).filter(|&p| p < n).collect()
}
