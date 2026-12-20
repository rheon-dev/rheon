//! The `seqtest` comparison of two specs of the bank: which two specs a
//! comparison reads, and the per-row sign of which side was closer. A pure
//! move out of `bank.rs`, which had reached its size cap.

use super::*;

/// A comparison's targets once its two sides have run: per target `t`,
/// `|resid_b| - |resid_a|` from the two structs -- positive when `a` was
/// closer on the row -- in the spec's layout order, NaN where either side
/// is null (a row one side did not predict is no trial). Any loss that
/// grows with `|resid|` orders the two sides the same way, so the sign is
/// the same test for absolute, squared or Huber loss.
pub(super) fn compare_targets(
    spec: &Spec,
    (a, b): (usize, usize),
    out: &[Option<StructArray>],
    layout: Layout<'_>,
) -> PolarsResult<Vec<Vec<f64>>> {
    let cmp = spec.model.compares().expect("resolved as a comparison");
    let side = |si: usize, name: &str| -> PolarsResult<Vec<f64>> {
        let st = out[si]
            .as_ref()
            .expect("the two sides of a comparison are assembled in the first phase");
        // The struct carries its own schema, so the field is found by name in
        // it rather than through polars.
        let i = st
            .fields()
            .iter()
            .position(|f| f.name.as_str() == name)
            .ok_or_else(|| {
                polars_err!(ColumnNotFound:
                    "spec {:?}: the field {:?} it compares is not in the output of the spec it \
                     reads. Set a and b to specs that write a residual for each target.",
                    spec.name, name
                )
            })?;
        let arr = st.values()[i]
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| {
                polars_err!(ComputeError:
                    "spec {:?}: the field {:?} it compares is not a Float64 field. Set a and b \
                     to specs whose residual fields are Float64.", spec.name, name
                )
            })?;
        Ok(f64_values(arr).into_owned())
    };
    spec.targets
        .iter()
        .map(|t| {
            let (fa, fb) = cmp.fields(t);
            let (ra, rb) = (side(a, &fa)?, side(b, &fb)?);
            let d = ra.iter().zip(&rb).map(|(x, y)| y.abs() - x.abs()).collect();
            Ok(gathered(d, layout))
        })
        .collect()
}

/// Resolve a `seqtest` comparison against the bank's specs: `a` and `b`
/// must be specs of the bank, and every target `t` must name a residual
/// field of both (`resid_<t>`, plus the side's grid suffix). The error names
/// what is there instead.
pub(super) fn resolve_compare(
    specs: &[Spec],
    spec: &Spec,
) -> Result<Option<(usize, usize)>, String> {
    let Some(cmp) = spec.model.compares() else {
        return Ok(None);
    };
    let mut idx = [0; 2];
    for (k, (side, name)) in [("a", cmp.a), ("b", cmp.b)].into_iter().enumerate() {
        let Some(si) = specs.iter().position(|s| s.name == name) else {
            let have: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
            return Err(format!(
                "spec {:?}: seqtest {side} = {name:?} names no spec of this bank, whose specs \
                 are {have:?}. Set {side} to the name of one of those specs.",
                spec.name
            ));
        };
        if matches!(specs[si].model, ModelKind::SeqTest { .. }) {
            return Err(format!(
                "spec {:?}: seqtest {side} = {name:?} is itself a seqtest, which writes no \
                 residuals to compare. Set {side} to a spec that predicts its targets.",
                spec.name
            ));
        }
        let resid = resid_fields(&specs[si]);
        for t in &spec.targets {
            let fields = cmp.fields(t);
            let want = if k == 0 { fields.0 } else { fields.1 };
            if !resid.contains(&want) {
                return Err(format!(
                    "spec {:?}: seqtest target {t:?} names no residual of {side} = {name:?}: \
                     it has no field {want:?}, and its residual fields are {resid:?}. Name each \
                     target as the part of a residual field after \"resid_\", and set \
                     {side}_suffix to the grid part after that.",
                    spec.name
                ));
            }
        }
        idx[k] = si;
    }
    Ok(Some((idx[0], idx[1])))
}
