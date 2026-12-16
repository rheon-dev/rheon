//! A kept fixture's frozen frame with the fields changed since its schema
//! taken from the current fixture's ([`moved_since`]).

use super::*;

/// `kept`, a kept fixture's frozen frame, with the struct fields that
/// [`MOVED_SINCE`] names taken from `now`, the current fixture's frame of
/// the same name, and the columns [`ADDED_SINCE`] names that it lacks
/// taken from `now` at their place there.
pub(crate) fn moved_since(kept: &DataFrame, now: &DataFrame) -> DataFrame {
    let kept = &added_since(kept, now);
    let moved = |name: &str| MOVED_SINCE.iter().any(|p| name.starts_with(p));
    let columns: Vec<Column> = kept
        .columns()
        .iter()
        .map(|k| {
            let ks = k.as_materialized_series();
            let (DataType::Struct(_), Some(ns)) = (
                ks.dtype(),
                now.column(k.name())
                    .ok()
                    .map(|c| c.as_materialized_series()),
            ) else {
                return k.clone();
            };
            let (kst, nst) = (ks.struct_().unwrap(), ns.struct_().unwrap());
            let fields: Vec<Series> = kst
                .fields_as_series()
                .into_iter()
                .map(|f| {
                    if moved(f.name()) {
                        nst.field_by_name(f.name()).unwrap_or(f)
                    } else {
                        f
                    }
                })
                .collect();
            StructChunked::from_series(ks.name().clone(), ks.len(), fields.iter())
                .unwrap()
                .with_outer_validity(kst.rechunk_validity())
                .into_series()
                .into_column()
        })
        .collect();
    DataFrame::new(kept.height(), columns).unwrap()
}

/// [`moved_since`]'s columns gained: `kept` with each column
/// [`ADDED_SINCE`] names that `now` has and `kept` lacks, in `now`'s order.
fn added_since(kept: &DataFrame, now: &DataFrame) -> DataFrame {
    let lacks = |n: &str| ADDED_SINCE.contains(&n) && kept.column(n).is_err();
    if !now.columns().iter().any(|c| lacks(c.name())) || now.height() != kept.height() {
        return kept.clone();
    }
    let columns: Vec<Column> = now
        .columns()
        .iter()
        .filter_map(|c| {
            if lacks(c.name()) {
                Some(c.clone())
            } else {
                kept.column(c.name()).ok().cloned()
            }
        })
        .collect();
    DataFrame::new(kept.height(), columns).unwrap()
}
