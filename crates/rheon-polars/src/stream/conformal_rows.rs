//! The conformal interval's per-row work, out of `run_instance`'s row loop
//! (task 375): reached only for a spec with a conformal tracker, and never
//! inlined, so the loop every other spec runs does not carry its code. Its
//! presence there, never run, cost `bank_seqtest` about 37 instructions a
//! row on x86 (spills and reloads in the inlined loop).

use super::*;

/// The radius each slot's interval is shown with, appended to a held row's
/// record: the tracker's multiplier times `sigma` as the row finds it.
/// `spread` is `None` for a model with no residual.
#[inline(never)]
pub(super) fn shown_radii(
    record: &mut Vec<f64>,
    cs: &[Conformal],
    ring: Option<&ResidWindow>,
    decay: Decay,
    spread: Option<pre_row_sigma::Spread<'_>>,
) {
    record.extend(cs.iter().enumerate().map(|(slot, c)| {
        let sig = spread.map_or(f64::NAN, |s| pre_row_sigma(ring, decay, s, slot));
        c.radius(sig).unwrap_or(f64::NAN)
    }));
}

/// Where a row's interval is written: its row `ri` of `n_rows`, and the
/// `block` of each of the three columns.
pub(super) struct At {
    pub ri: usize,
    pub n_rows: usize,
    pub block: usize,
}

/// Clamp a finite conformal interval `(lo, hi)` into optional finite censoring
/// limits `(left, right)` when ordered (`left < right`). Leaves `NaN` / non-
/// finite bounds and non-Tobit specs (`None`) untouched.
#[inline]
pub(super) fn clamp_bounds(
    lo: f64,
    hi: f64,
    limits: Option<(Option<f64>, Option<f64>)>,
) -> (f64, f64) {
    let Some((l, u)) = limits else {
        return (lo, hi);
    };
    if !(lo.is_finite() && hi.is_finite()) {
        return (lo, hi);
    }
    if let (Some(lv), Some(uv)) = (l, u)
        && !(lv.is_finite() && uv.is_finite() && lv < uv)
    {
        return (lo, hi);
    }
    let mut lo = lo;
    let mut hi = hi;
    if let Some(lv) = l
        && lv.is_finite()
    {
        lo = lo.max(lv);
        hi = hi.max(lv);
    }
    if let Some(uv) = u
        && uv.is_finite()
    {
        lo = lo.min(uv);
        hi = hi.min(uv);
    }
    (lo, hi)
}

/// The conformal interval is `pred ± q`, `q = m·sigma` read before the
/// row, then the row's own score moves `m`. `sigma` is the pre-row value,
/// the one the row's `sigma` field shows. `held` is the rows waiting for
/// their labels, read under `conformal_rate = "auto"` (0 otherwise), the
/// released one's record already off the front. `late` is the own weight of
/// a row learned behind younger ones and the decay it has already taken,
/// whose product `w` is.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn step_conformal(
    cs: &mut [Conformal],
    out: &mut [f64],
    at: At,
    (pred, resid, sig, ys): score_rows::ScoreRowSlices<'_>,
    nc: usize,
    (emit, learn): (bool, bool),
    shown_radius: Option<&[f64]>,
    (lam, w, late): (f64, f64, Option<(f64, f64)>),
    held: usize,
    bounds: Option<(Option<f64>, Option<f64>)>,
) {
    for (slot, c) in cs.iter_mut().enumerate() {
        if emit {
            let i = slot * at.n_rows + at.ri;
            let p = pred[slot];
            let q = c
                .radius(sig.get(slot).copied().unwrap_or(f64::NAN))
                .unwrap_or(f64::NAN);
            let (lo, hi) = clamp_bounds(p - q, p + q, bounds);
            out[i] = lo;
            out[at.block + i] = hi;
            out[2 * at.block + i] = c.coverage().unwrap_or(f64::NAN);
        }
        if learn {
            if let Some((own, age)) = late {
                c.hold_late_row(own, age);
            }
            let shown = shown_radius.map(|q| q[slot]);
            if bounds.is_some() {
                let p = pred[slot];
                let q = match shown {
                    Some(a) => a,
                    None => c
                        .radius(sig.get(slot).copied().unwrap_or(f64::NAN))
                        .unwrap_or(f64::NAN),
                };
                let (lo, hi) = clamp_bounds(p - q, p + q, bounds);
                let yj = ys.get(slot / nc).copied().flatten().unwrap_or(f64::NAN);
                let hit = (lo.is_finite() && hi.is_finite() && yj.is_finite())
                    .then_some(lo <= yj && yj <= hi);
                c.update_against_hit(resid[slot], sig[slot], lam, w, shown, hit, held);
            } else {
                c.update_against(resid[slot], sig[slot], lam, w, shown, held);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::clamp_bounds;

    #[test]
    fn clamp_bounds_holds_tobit_intervals_inside_ordered_limits() {
        // Non-Tobit specs pass `None` and leave bounds bit-identical.
        assert_eq!(clamp_bounds(-2.5, 4.5, None), (-2.5, 4.5));
        // Left-only, right-only, and two-sided clamping.
        assert_eq!(clamp_bounds(-1.2, 1.8, Some((Some(0.0), None))), (0.0, 1.8));
        assert_eq!(clamp_bounds(0.5, 6.0, Some((None, Some(4.0)))), (0.5, 4.0));
        assert_eq!(
            clamp_bounds(-3.0, 7.0, Some((Some(0.0), Some(4.0)))),
            (0.0, 4.0)
        );
        // Both ends past one side collapse to the limit without crossing.
        assert_eq!(
            clamp_bounds(-5.0, -1.0, Some((Some(0.0), Some(4.0)))),
            (0.0, 0.0)
        );
        assert_eq!(
            clamp_bounds(5.0, 9.0, Some((Some(0.0), Some(4.0)))),
            (4.0, 4.0)
        );
        // NaN bounds and crossed limits are left untouched.
        let (lo, hi) = clamp_bounds(f64::NAN, 1.0, Some((Some(0.0), Some(4.0))));
        assert!(lo.is_nan() && hi == 1.0);
        assert_eq!(
            clamp_bounds(-1.0, 5.0, Some((Some(4.0), Some(4.0)))),
            (-1.0, 5.0)
        );
        assert_eq!(
            clamp_bounds(-1.0, 5.0, Some((Some(5.0), Some(2.0)))),
            (-1.0, 5.0)
        );
    }
}
