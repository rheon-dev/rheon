//! A `tobit` spec's brackets as the bank reads them (docs/PLAN.md task
//! 853), kept apart from `bank.rs` to hold that file under the
//! repository's source-size cap.

use super::*;

/// Whether optional censoring limits `(l, u)` are finite and ordered (`l < u`
/// when both are present). Matches `TobitCfg::ordered`.
#[inline]
pub(crate) fn ordered_limits(l: Option<f64>, u: Option<f64>) -> bool {
    if l.is_some_and(|v| !v.is_finite()) || u.is_some_and(|v| !v.is_finite()) {
        return false;
    }
    match (l, u) {
        (Some(lv), Some(uv)) => lv < uv,
        _ => true,
    }
}

/// Whether a released held row of a bracketed `tobit` spec carries at least
/// one target that teaches the model (matching `TobitCfg::target_row`).
pub(crate) fn bracket_row_learnable(spec: &Spec, xs: &[f64], ys: &[Option<f64>]) -> bool {
    let Some((l, u)) = spec.tobit_row_limits(xs) else {
        return ys.iter().any(Option::is_some);
    };
    if !ordered_limits(l, u) {
        return false;
    }
    let mut b_off = spec.m();
    for (j, t) in spec.targets.defs().iter().enumerate() {
        if t.bounds.is_some() {
            let lo = ys.get(b_off).copied().flatten().filter(|v| usable(*v));
            let hi = ys.get(b_off + 1).copied().flatten().filter(|v| usable(*v));
            b_off += 2;
            if !matches!(
                rheon_core::bracket(lo, hi, l, u),
                rheon_core::Bracket::Null | rheon_core::Bracket::Crossed
            ) {
                return true;
            }
        } else if ys.get(j).copied().flatten().is_some_and(usable) {
            return true;
        }
    }
    false
}

/// Whether a released held row of a bracketed `tobit` spec became learnable
/// only once its look-ahead formula target(s) resolved: limits are ordered,
/// no non-formula target (plain or bracket) was learnable at arrival, and at
/// least one formula target resolved with a usable value.
pub(crate) fn bracket_row_learned_late(
    spec: &Spec,
    xs: &[f64],
    ys: &[Option<f64>],
    formula_slots: &[usize],
) -> bool {
    let Some((l, u)) = spec.tobit_row_limits(xs) else {
        return false;
    };
    if !ordered_limits(l, u) {
        return false;
    }
    let mut b_off = spec.m();
    let mut formula = false;
    for (j, t) in spec.targets.defs().iter().enumerate() {
        if t.bounds.is_some() {
            let lo = ys.get(b_off).copied().flatten().filter(|v| usable(*v));
            let hi = ys.get(b_off + 1).copied().flatten().filter(|v| usable(*v));
            b_off += 2;
            if !matches!(
                rheon_core::bracket(lo, hi, l, u),
                rheon_core::Bracket::Null | rheon_core::Bracket::Crossed
            ) {
                return false;
            }
        } else if formula_slots.contains(&j) {
            if ys.get(j).copied().flatten().is_some_and(usable) {
                formula = true;
            }
        } else if ys.get(j).copied().flatten().is_some_and(usable) {
            return false;
        }
    }
    formula
}

/// A `tobit` spec's brackets (docs/PLAN.md task 853): each bracket's two
/// ends appended after the targets, in target order, as the model reads
/// them, and its own slot filled with the value it records where its ends
/// meet once held to the row's limits (`rheon_core::bracket_point`), what
/// `resid` and the checks read, and NaN elsewhere.
///
/// Returns per-row `learnable` flags (`true` iff limits are ordered and at
/// least one plain or bracket target teaches the model), so `rows_learned`
/// and `last_learned` exclude crossed brackets, `[L, U]`-covering no-op
/// brackets, and crossed-limit rows without moving `describe()` or
/// `weight_sum`.
pub(super) fn fill(
    chunk: &ArrowChunk,
    spec: &Spec,
    layout: Layout<'_>,
    optional: &dyn Fn(&str) -> bool,
    cols: &mut Vec<Vec<f64>>,
) -> PolarsResult<Vec<bool>> {
    let n = chunk.height();
    let ModelKind::Tobit(tb) = &spec.model else {
        return Ok(vec![true; n]);
    };
    let limit = |fixed: Option<f64>, column: &Option<String>, role: &str| match column {
        // Read as the row's own copy of it is: a limit's column is held as a
        // feature's is, in its own type and in the source's chunks.
        Some(c) => chunk
            .row_column(spec, role, c)
            .map(|v| Some(v.values(layout))),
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
    let limits_ok: Vec<bool> = (0..n)
        .map(|i| ordered_limits(lo_lim.as_ref().map(|v| v[i]), hi_lim.as_ref().map(|v| v[i])))
        .collect();
    let mut learnable = vec![false; n];
    for (j, t) in spec.targets.defs().iter().enumerate() {
        let Some([lo_c, hi_c]) = &t.bounds else {
            // Plain target beside a bracket target: learnable when limits are
            // ordered and the target value is usable.
            for i in 0..n {
                if limits_ok[i] && usable(cols[j][i]) {
                    learnable[i] = true;
                }
            }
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
                let b = rheon_core::bracket(open(lo[i]), open(hi[i]), l, u);
                if limits_ok[i]
                    && !matches!(b, rheon_core::Bracket::Null | rheon_core::Bracket::Crossed)
                {
                    learnable[i] = true;
                }
                match b {
                    rheon_core::Bracket::Point(v) => v,
                    _ => f64::NAN,
                }
            })
            .collect();
        cols.push(lo);
        cols.push(hi);
    }
    Ok(learnable)
}
