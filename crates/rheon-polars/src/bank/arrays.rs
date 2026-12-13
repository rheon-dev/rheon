//! The output arrays that are not one `F64Column` each, built by hand, and
//! the naming of each spec's struct array as a polars column. Moved out of
//! `bank.rs` to keep that file under the repository's per-file size cap.

use super::*;

/// The three output fields that do not come from an [`F64Column`], as Arrow
/// arrays: the drift flag, the selected slot's name, and the selected and
/// averaged predictions (docs/PLAN.md task 86).
pub(super) fn opt_f64_array(vals: &[Option<f64>]) -> Box<dyn ArrowArray> {
    let values: Vec<f64> = vals.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let validity = MutableBitmap::from_trusted_len_iter(vals.iter().map(Option::is_some));
    let validity = (validity.unset_bits() > 0).then(|| validity.into());
    Box::new(PrimitiveArray::new(
        ArrowDataType::Float64,
        values.into(),
        validity,
    ))
}

pub(super) fn opt_bool_array(vals: &[Option<bool>]) -> Box<dyn ArrowArray> {
    let values = MutableBitmap::from_trusted_len_iter(vals.iter().map(|v| v.unwrap_or(false)));
    let validity = MutableBitmap::from_trusted_len_iter(vals.iter().map(Option::is_some));
    let validity = (validity.unset_bits() > 0).then(|| validity.into());
    Box::new(BooleanArray::new(
        ArrowDataType::Boolean,
        values.into(),
        validity,
    ))
}

/// The `coef` field: a list per row, null where the row carried none. Built by
/// hand rather than through a builder because the nulls are nested -- a null
/// list and a null *inside* a list are different things, and the finite-or-null
/// contract applies to both.
pub(super) fn coef_list_array(coef: &[Option<&Vec<f64>>]) -> Box<dyn ArrowArray> {
    let mut offsets: Vec<i64> = Vec::with_capacity(coef.len() + 1);
    offsets.push(0);
    let mut values: Vec<f64> = Vec::new();
    let mut inner = MutableBitmap::new();
    let mut outer = MutableBitmap::with_capacity(coef.len());
    for v in coef {
        match v {
            Some(flat) => {
                for &c in flat.iter() {
                    let ok = c.is_finite();
                    values.push(if ok { c } else { f64::NAN });
                    inner.push(ok);
                }
                outer.push(true);
            }
            None => outer.push(false),
        }
        offsets.push(values.len() as i64);
    }
    let inner_validity = (inner.unset_bits() > 0).then(|| inner.into());
    let child = PrimitiveArray::new(ArrowDataType::Float64, values.into(), inner_validity);
    let dtype = ListArray::<i64>::default_datatype(ArrowDataType::Float64);
    let outer_validity = (outer.unset_bits() > 0).then(|| outer.into());
    Box::new(ListArray::<i64>::new(
        dtype,
        OffsetsBuffer::try_from(offsets).expect("offsets are monotonic by construction"),
        Box::new(child),
        outer_validity,
    ))
}

/// Flat CSR float lists (`List(Float64)`) for `hmm` smoothed state lists
/// under delayed learning or `smooth_span`. Reuses `data` in place when rows
/// arrived in strictly increasing order (`ordered == true`).
pub(super) fn flat_f64_list_array(
    n: usize,
    mut runs: Vec<(usize, usize, usize)>,
    mut data: Vec<f64>,
    ordered: bool,
) -> Box<dyn ArrowArray> {
    let mut offsets: Vec<i64> = Vec::with_capacity(n + 1);
    offsets.push(0);
    let mut outer = MutableBitmap::with_capacity(n);
    let (values, inner) = if ordered {
        let mut cur = 0usize;
        let mut r_idx = 0usize;
        for r in 0..n {
            if r_idx < runs.len() && runs[r_idx].0 == r {
                let (_, start, len) = runs[r_idx];
                debug_assert_eq!(start, cur);
                cur += len;
                outer.push(true);
                r_idx += 1;
            } else {
                outer.push(false);
            }
            offsets.push(cur as i64);
        }
        debug_assert_eq!(r_idx, runs.len());
        debug_assert_eq!(cur, data.len());
        let mut inner = MutableBitmap::with_capacity(data.len());
        for x in &mut data {
            let ok = x.is_finite();
            if !ok {
                *x = f64::NAN;
            }
            inner.push(ok);
        }
        (data, inner)
    } else {
        runs.sort_unstable_by_key(|r| r.0);
        let mut values: Vec<f64> = Vec::with_capacity(data.len());
        let mut inner = MutableBitmap::with_capacity(data.len());
        let mut r_idx = 0usize;
        for r in 0..n {
            if r_idx < runs.len() && runs[r_idx].0 == r {
                let (_, start, len) = runs[r_idx];
                for &c in &data[start..start + len] {
                    let ok = c.is_finite();
                    values.push(if ok { c } else { f64::NAN });
                    inner.push(ok);
                }
                outer.push(true);
                r_idx += 1;
            } else {
                outer.push(false);
            }
            offsets.push(values.len() as i64);
        }
        debug_assert_eq!(r_idx, runs.len());
        (values, inner)
    };
    let inner_validity = (inner.unset_bits() > 0).then(|| inner.into());
    let child = PrimitiveArray::new(ArrowDataType::Float64, values.into(), inner_validity);
    let dtype = ListArray::<i64>::default_datatype(ArrowDataType::Float64);
    let outer_validity = (outer.unset_bits() > 0).then(|| outer.into());
    Box::new(ListArray::<i64>::new(
        dtype,
        OffsetsBuffer::try_from(offsets).expect("offsets are monotonic by construction"),
        Box::new(child),
        outer_validity,
    ))
}

/// Nested coefficient lists (`List(List(Float64))`) built directly from flat
/// CSR buffers for delayed or `smooth_span` `kalman` outputs: `None` on rows
/// with zero emissions (`null`, never `[]`), and one inner list per emission
/// in release/close order.
pub(super) fn flat_nested_f64_list_array(
    n: usize,
    mut runs: Vec<(usize, usize, usize)>,
    inner_ends: Vec<usize>,
    mut data: Vec<f64>,
    ordered: bool,
) -> Box<dyn ArrowArray> {
    let mut outer_offsets: Vec<i64> = Vec::with_capacity(n + 1);
    outer_offsets.push(0);
    let mut outer = MutableBitmap::with_capacity(n);
    let mut inner_offsets: Vec<i64> = Vec::with_capacity(inner_ends.len() + 1);
    inner_offsets.push(0);
    let (values, inner) = if ordered {
        let mut cur_elem = 0usize;
        let mut r_idx = 0usize;
        for r in 0..n {
            if r_idx < runs.len() && runs[r_idx].0 == r {
                let (_, elem_start, elem_count) = runs[r_idx];
                debug_assert_eq!(elem_start, cur_elem);
                cur_elem += elem_count;
                outer.push(true);
                r_idx += 1;
            } else {
                outer.push(false);
            }
            outer_offsets.push(cur_elem as i64);
        }
        debug_assert_eq!(r_idx, runs.len());
        debug_assert_eq!(cur_elem, inner_ends.len());
        inner_offsets.extend(inner_ends.iter().map(|&end| end as i64));
        let mut inner = MutableBitmap::with_capacity(data.len());
        for x in &mut data {
            let ok = x.is_finite();
            if !ok {
                *x = f64::NAN;
            }
            inner.push(ok);
        }
        (data, inner)
    } else {
        runs.sort_unstable_by_key(|r| r.0);
        let mut values: Vec<f64> = Vec::with_capacity(data.len());
        let mut inner = MutableBitmap::with_capacity(data.len());
        let mut r_idx = 0usize;
        for r in 0..n {
            if r_idx < runs.len() && runs[r_idx].0 == r {
                let (_, elem_start, elem_count) = runs[r_idx];
                for e in elem_start..elem_start + elem_count {
                    let s = if e == 0 { 0 } else { inner_ends[e - 1] };
                    let end = inner_ends[e];
                    for &c in &data[s..end] {
                        let ok = c.is_finite();
                        values.push(if ok { c } else { f64::NAN });
                        inner.push(ok);
                    }
                    inner_offsets.push(values.len() as i64);
                }
                outer.push(true);
                r_idx += 1;
            } else {
                outer.push(false);
            }
            outer_offsets.push((inner_offsets.len() - 1) as i64);
        }
        debug_assert_eq!(r_idx, runs.len());
        (values, inner)
    };
    let inner_validity = (inner.unset_bits() > 0).then(|| inner.into());
    let leaf = PrimitiveArray::new(ArrowDataType::Float64, values.into(), inner_validity);
    let inner_dtype = ListArray::<i64>::default_datatype(ArrowDataType::Float64);
    let child = ListArray::<i64>::new(
        inner_dtype,
        OffsetsBuffer::try_from(inner_offsets).expect("offsets are monotonic by construction"),
        Box::new(leaf),
        None,
    );
    let dtype = ListArray::<i64>::default_datatype(child.dtype().clone());
    let outer_validity = (outer.unset_bits() > 0).then(|| outer.into());
    Box::new(ListArray::<i64>::new(
        dtype,
        OffsetsBuffer::try_from(outer_offsets).expect("offsets are monotonic by construction"),
        Box::new(child),
        outer_validity,
    ))
}

/// Clock-typed lists (`List(<clock_dtype>)`) built directly from flat CSR
/// buffers for `smoothed_for` under delayed learning or `smooth_span`.
pub(super) fn flat_clock_list_array(
    clock: &crate::stream::ClockDtype,
    n: usize,
    mut runs: Vec<(usize, usize, usize)>,
    data: Vec<Option<ClockValue>>,
    ordered: bool,
) -> Box<dyn ArrowArray> {
    let mut offsets: Vec<i64> = Vec::with_capacity(n + 1);
    offsets.push(0);
    let mut outer = MutableBitmap::with_capacity(n);
    let child = if ordered {
        let mut cur = 0usize;
        let mut r_idx = 0usize;
        for r in 0..n {
            if r_idx < runs.len() && runs[r_idx].0 == r {
                let (_, start, len) = runs[r_idx];
                debug_assert_eq!(start, cur);
                cur += len;
                outer.push(true);
                r_idx += 1;
            } else {
                outer.push(false);
            }
            offsets.push(cur as i64);
        }
        debug_assert_eq!(r_idx, runs.len());
        debug_assert_eq!(cur, data.len());
        clock.array(&data)
    } else {
        runs.sort_unstable_by_key(|r| r.0);
        let mut flat: Vec<Option<ClockValue>> = Vec::with_capacity(data.len());
        let mut r_idx = 0usize;
        for r in 0..n {
            if r_idx < runs.len() && runs[r_idx].0 == r {
                let (_, start, len) = runs[r_idx];
                flat.extend_from_slice(&data[start..start + len]);
                outer.push(true);
                r_idx += 1;
            } else {
                outer.push(false);
            }
            offsets.push(flat.len() as i64);
        }
        debug_assert_eq!(r_idx, runs.len());
        clock.array(&flat)
    };
    let dtype = ListArray::<i64>::default_datatype(child.dtype().clone());
    let outer_validity = (outer.unset_bits() > 0).then(|| outer.into());
    Box::new(ListArray::<i64>::new(
        dtype,
        OffsetsBuffer::try_from(offsets).expect("offsets are monotonic by construction"),
        child,
        outer_validity,
    ))
}

/// One spec's struct array as a named polars column. Naming the struct is
/// the whole of what the polars adapter adds to an Arrow output.
pub(super) fn named_column(spec: &Spec, st: StructArray) -> PolarsResult<Column> {
    Ok(Series::from_arrow(spec.name.as_str().into(), Box::new(st))?.into())
}

/// Every spec's struct array, named, in spec order.
pub(super) fn named_columns(specs: &[Spec], arrays: Vec<StructArray>) -> PolarsResult<Vec<Column>> {
    debug_assert_eq!(specs.len(), arrays.len(), "one struct array per spec");
    specs
        .iter()
        .zip(arrays)
        .map(|(s, st)| named_column(s, st))
        .collect()
}
