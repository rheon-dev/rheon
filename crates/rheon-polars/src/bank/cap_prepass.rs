//! The state-cap pre-pass (review 584, P5-1): a chunk whose rows would take
//! a state the data sizes past its cap is refused whole, before any stream
//! learns, so the bank is left as it was, as the window ring's pre-pass
//! leaves it (`Stream::window_prepass`). Each group whose rows could pass the
//! cap, by the most a row adds ([`Stream::could_pass_state_cap`]), runs them
//! first on a copy of its state, which is dropped: only near the cap does a
//! group pay for the copy. The rows held for their labels (`embargo`, a
//! formula target, `label_clock`) are checked the same way against a
//! `max_state_bytes` the spec gives (review 584, P4a-8). A spec that closes
//! its groups on a session change is replayed span by span, a fresh stream
//! at each boundary, as the run does. A spec whose rows read another spec's
//! output of this chunk (`prior_from`, `compare`) is not replayed: its copy
//! would need the parents' outputs of the chunk, which only the layered run
//! makes; there the run's own refusal stops the bank, and the state saved
//! before the chunk loads under a larger cap.
use super::*;
use refusals::over_state_cap_before;

/// Whether a spec's chunk can be replayed on a copy before it is learned:
/// not where its rows read another spec's output of this chunk, which the
/// copy has not got.
pub(super) fn runs(derived: &SpecDerived) -> bool {
    derived.prior_parent.is_none() && derived.compare.is_none()
}

/// The refusal of the first group whose copy passes its cap, if any.
pub(super) fn refusal(
    work: &[(usize, &GroupKey, &[usize], usize, &mut Stream)],
    specs: &[Spec],
    derived: &[SpecDerived],
    cfgs: &[ClockCfg],
    cols: &[SpecColumns],
    formulas: &[Option<FormulaBundle>],
) -> Option<PolarsError> {
    let at_risk = |si: usize, rows: usize, stream: &Stream| {
        runs(&derived[si])
            && (stream.could_pass_state_cap(rows) || stream.held_rows_could_pass(&specs[si], rows))
    };
    if !work
        .iter()
        .any(|(si, _, idx, _, stream)| at_risk(*si, idx.len(), stream))
    {
        return None;
    }
    let replay =
        |(si, key, idx, base, stream): &(usize, &GroupKey, &[usize], usize, &mut Stream)| {
            let spec = &specs[*si];
            if !at_risk(*si, idx.len(), stream) {
                return None;
            }
            // The rows held for their labels rise and fall within a run, so
            // near their cap the copy runs a row at a time and is read after
            // each: the refusal is then the same at any chunking.
            let row_by_row = stream.held_rows_could_pass(spec, idx.len());
            let sc = &cols[*si];
            let gh = crate::stream::draw_group_hash(spec, key);
            let mut copy = Stream::restore_owned_for(spec, gh, stream.save()).ok()?;
            // A session close splits the rows as the run splits them: the
            // span before each boundary, then a fresh stream's rows.
            let bounds = match (spec.closes_on_session(), sc.session.as_deref()) {
                (true, Some(sess)) => {
                    super::session_bounds(&copy, sess, sc.weight.as_deref(), idx.len(), *base)
                }
                _ => Vec::new(),
            };
            let coef_at = crate::stream::last_accepted_for_chunk(
                &copy,
                &cfgs[*si],
                &sc.features,
                sc.clock.as_ref(),
                sc.session.as_deref(),
                sc.weight.as_deref(),
                &bounds,
                *base,
                idx.len(),
            );
            let formula_targets = formulas[*si].as_ref().map(|b| b.targets(key));
            let (n_models, n_slots) = (copy.n_models(), copy.n_slots());
            let run_rows = ChunkOut::run_rows(spec, n_models, n_slots);
            let mut rows = FeatureRows::pooled();
            let mut off = 0;
            let mut next_bound = 0;
            while off < idx.len() {
                if bounds.get(next_bound) == Some(&off) {
                    next_bound += 1;
                    copy = Stream::new_for(spec, gh).ok()?;
                }
                let end = bounds.get(next_bound).copied().unwrap_or(idx.len());
                let run = &idx[off..end.min(off + if row_by_row { 1 } else { run_rows })];
                let mut out = run_buffers(None, spec, n_models, n_slots, run.len());
                sc.features.rows_into(&mut rows, *base + off, run.len());
                copy.process_chunk_with_prior(
                    spec,
                    &cfgs[*si],
                    &rows,
                    &sc.targets,
                    sc.clock.as_ref(),
                    sc.label.as_ref(),
                    sc.session.as_deref(),
                    sc.weight.as_deref(),
                    run,
                    *base + off,
                    &mut out,
                    coef_at,
                    formula_targets,
                    None,
                    None,
                )
                .ok()?;
                copy.remember_last(&out);
                off += run.len();
                if copy.window_over_budget().is_some() {
                    return None;
                }
                if let Some((bytes, cap, owner)) = copy.state_over_cap() {
                    return Some(over_state_cap_before(spec, key, bytes, cap, owner));
                }
                if let Some((bytes, cap)) = copy.held_rows_over(spec) {
                    return Some(over_state_cap_before(
                        spec,
                        key,
                        bytes,
                        cap,
                        crate::stream::StateCapOwner::HeldRows,
                    ));
                }
            }
            None
        };
    if par() {
        work.par_iter().find_map_first(replay)
    } else {
        work.iter().find_map(replay)
    }
}
