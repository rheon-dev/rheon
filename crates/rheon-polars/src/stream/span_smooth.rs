//! The smoother on the clock (`smooth_span`) in a stream: the spans a row
//! closes before the model reads it, and the values they close written
//! onto the row as lists (PLAN 538, Fable's Q10). A file of its own because
//! `stream.rs` stands near the source-size cap.
//!
//! A row the model learns where it sits closes its spans in its own step.
//! Under an `embargo` the stream learns a row late, so it closes them here:
//! before a released row is learned, at that row's stamp less the embargo
//! (the value holds the rows known before `p(n) + Δ`), and before a row of
//! positive weight it only scores, at its stamp. The values wait in the
//! model until a row of the output takes them, so a release in `drain_to`,
//! which writes no row, leaves them to the next row with weight.

use super::*;

/// Close the spans `stamp` reaches, `delay` short of the span: before a
/// release, the embargo; before a row only scored, 0.
#[inline(never)]
pub(super) fn close(model: &mut AnyModel, stamp: Option<Stamp>, delay: f64) {
    if let Some(now) = stamp {
        model.smooth_close(now, delay);
    }
}

/// Where [`write`] puts the values: the instance's list outputs.
pub(super) struct SpanOut<'o> {
    pub coef: Option<&'o mut Vec<NestedListRow>>,
    pub se: Option<&'o mut Vec<NestedListRow>>,
    pub states: &'o mut [Vec<Option<Vec<f64>>>],
    pub labels: &'o mut [Vec<ClockListRow>],
    pub n_rows: usize,
}

/// The values the model's spans closed, appended to output row `at`'s
/// lists in the order they closed: `kalman`'s one element a value (each
/// target's `smoothed_for` the value's label on its own target and null on
/// the others, its coefficients in its target's place and NaN elsewhere),
/// `hmm`'s a state probability a list and the label. A row past the output
/// leaves them in the model.
#[inline(never)]
pub(super) fn write(model: &mut AnyModel, out: SpanOut<'_>, at: usize) {
    if at >= out.n_rows {
        return;
    }
    let mut got: Vec<rheon_core::SmoothedRow> = Vec::new();
    if !model.take_span_smoothed(&mut got) || got.is_empty() {
        return;
    }
    if !out.states.is_empty() {
        for v in &got {
            for (s, slot) in out.states.iter_mut().enumerate() {
                slot[at]
                    .get_or_insert_with(Vec::new)
                    .push(v.coef.get(s).copied().unwrap_or(f64::NAN));
            }
            if let Some(labels) = out.labels.first_mut() {
                labels[at].get_or_insert_with(Vec::new).push(Some(v.label));
            }
        }
        return;
    }
    let m = out.labels.len();
    let (mut coef, mut se) = (out.coef, out.se);
    for v in &got {
        for (j, slot) in out.labels.iter_mut().enumerate() {
            let label = (j == v.target).then_some(v.label);
            slot[at].get_or_insert_with(Vec::new).push(label);
        }
        let k = v.coef.len();
        let place = |vals: &[f64], root: bool| -> Vec<f64> {
            let mut row = vec![f64::NAN; m * k];
            for (o, x) in row[v.target * k..(v.target + 1) * k].iter_mut().zip(vals) {
                *o = if root && !x.is_nan() {
                    x.max(0.0).sqrt()
                } else {
                    *x
                };
            }
            row
        };
        if let Some(o) = coef.as_deref_mut() {
            o[at]
                .get_or_insert_with(Vec::new)
                .push(place(&v.coef, false));
        }
        if let Some(o) = se.as_deref_mut() {
            o[at].get_or_insert_with(Vec::new).push(place(&v.var, true));
        }
    }
}
