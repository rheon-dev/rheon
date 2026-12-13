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

/// Close the spans `stamp` reaches, `delay` short of the span (or at exact
/// nanosecond threshold `len_ns` on a temporal clock): before a release, the
/// embargo; before a row only scored, 0.
#[inline(never)]
pub(super) fn close(model: &mut AnyModel, stamp: Option<Stamp>, delay: f64, len_ns: Option<i128>) {
    if let Some(now) = stamp {
        model.smooth_close_ns(now, delay, len_ns);
    }
}

/// Reset `inst`, first closing any open `smooth_span` observations on the old
/// model and carrying them onto the freshly rebuilt model so they are written
/// once without losing rows or violating out-of-sample order.
#[inline(never)]
pub(super) fn reset_with_close(inst: &mut Instance<'_>) {
    if inst.spec.smooth_span().is_some() && inst.model.is_learn() {
        let model = inst.model.get_mut();
        model.span_close_all();
        let mut closed = Vec::new();
        model.take_span_smoothed(&mut closed);
        inst.reset();
        if !closed.is_empty() {
            inst.model.get_mut().push_span_closed(closed);
        }
    } else {
        inst.reset();
    }
}

/// Where [`write`] puts the values: the instance's list outputs.
pub(super) struct SpanOut<'o> {
    pub coef: &'o mut [Vec<NestedListRow>],
    pub se: &'o mut [Vec<NestedListRow>],
    pub states: &'o mut [Vec<Option<Vec<f64>>>],
    pub labels: &'o mut [Vec<ClockListRow>],
    pub n_rows: usize,
}

/// The values the model's spans closed, appended to output row `at`'s
/// lists in the order they closed: `kalman`'s one field per target (each
/// target's `smoothed_coef_<t>`, `smoothed_se_coef_<t>`, and
/// `smoothed_for_<t>` receiving only its own observations, with inner lists
/// of exact length `k`), `hmm`'s a state probability a list and the label. A
/// row past the output leaves them in the model.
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
    for v in got {
        let t = v.target;
        if let Some(slot) = out.labels.get_mut(t) {
            slot[at].get_or_insert_with(Vec::new).push(Some(v.label));
        }
        if let Some(o) = out.coef.get_mut(t) {
            o[at].get_or_insert_with(Vec::new).push(v.coef);
        }
        if let Some(o) = out.se.get_mut(t) {
            let se: Vec<f64> = v
                .var
                .iter()
                .map(|&x| {
                    if x.is_nan() {
                        f64::NAN
                    } else {
                        x.max(0.0).sqrt()
                    }
                })
                .collect();
            o[at].get_or_insert_with(Vec::new).push(se);
        }
    }
}
