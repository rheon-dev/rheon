//! A `tobit` spec's brackets as the bank reads them (docs/PLAN.md task
//! 853), kept apart from `bank.rs` to hold that file under the
//! repository's source-size cap.

use super::*;

/// A `tobit` spec's brackets (docs/PLAN.md task 853): each bracket's two
/// ends appended after the targets, in target order, as the model reads
/// them, and its own slot filled with the value it records where its ends
/// meet once held to the row's limits (`rheon_core::bracket_point`), what
/// `resid` and the checks read, and NaN elsewhere.
pub(super) fn fill(
    chunk: &ArrowChunk,
    spec: &Spec,
    layout: Layout<'_>,
    optional: &dyn Fn(&str) -> bool,
    cols: &mut Vec<Vec<f64>>,
) -> PolarsResult<()> {
    let n = chunk.height();
    let ModelKind::Tobit(tb) = &spec.model else {
        return Ok(());
    };
    let limit = |fixed: Option<f64>, column: &Option<String>, role: &str| match column {
        Some(c) => f64_column(chunk, spec, role, c, layout).map(Some),
        None => Ok(fixed.map(|v| vec![v; n])),
    };
    let lo_lim = limit(tb.left, &tb.left_column, "left_column")?;
    let hi_lim = limit(tb.right, &tb.right_column, "right_column")?;
    let end = |c: &str, role: &str| {
        if optional(c) {
            Ok(vec![f64::NAN; n])
        } else {
            f64_column(chunk, spec, role, c, layout)
        }
    };
    let open = |v: f64| usable(v).then_some(v);
    for (j, t) in spec.targets.defs().iter().enumerate() {
        let Some([lo_c, hi_c]) = &t.bounds else {
            continue;
        };
        let (lo, hi) = (end(lo_c, "lower_bound")?, end(hi_c, "upper_bound")?);
        cols[j] = (0..n)
            .map(|i| {
                let l = lo_lim.as_ref().map(|v| v[i]);
                let u = hi_lim.as_ref().map(|v| v[i]);
                if l.is_some_and(|v| !v.is_finite()) || u.is_some_and(|v| !v.is_finite()) {
                    return f64::NAN;
                }
                rheon_core::bracket_point(open(lo[i]), open(hi[i]), l, u).unwrap_or(f64::NAN)
            })
            .collect();
        cols.push(lo);
        cols.push(hi);
    }
    Ok(())
}
