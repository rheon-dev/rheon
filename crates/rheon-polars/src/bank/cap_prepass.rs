//! The state-cap pre-pass (review 584, P5-1): a chunk whose rows would take
//! a state the data sizes past its cap is refused whole, before any stream
//! learns, so the bank is left as it was, as the window ring's pre-pass
//! leaves it (`Stream::window_prepass`). Each group whose rows could pass the
//! cap, by the most a row adds ([`Stream::could_pass_state_cap`]), runs them
//! first on a copy of its state, which is dropped: only near the cap does a
//! group pay for the copy. A spec whose rows read another spec's output this
//! chunk (`prior_from`, `compare`) or start a fresh stream within it (a
//! session close) is not replayed; there the run's own refusal stops the
//! bank, and the state saved before the chunk loads under a larger cap.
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
    if !work.iter().any(|(si, _, idx, _, stream)| {
        runs(&derived[*si]) && stream.could_pass_state_cap(idx.len())
    }) {
        return None;
    }
    let replay =
        |(si, key, idx, base, stream): &(usize, &GroupKey, &[usize], usize, &mut Stream)| {
            let spec = &specs[*si];
            if !runs(&derived[*si]) || !stream.could_pass_state_cap(idx.len()) {
                return None;
            }
            let sc = &cols[*si];
            if spec.closes_on_session() && sc.session.is_some() {
                return None;
            }
            let gh = crate::stream::draw_group_hash(spec, key);
            let mut copy = Stream::restore_owned_for(spec, gh, stream.save()).ok()?;
            let coef_at = crate::stream::last_accepted_for_chunk(
                &copy,
                &cfgs[*si],
                &sc.features,
                sc.clock.as_ref(),
                sc.session.as_deref(),
                sc.weight.as_deref(),
                &[],
                *base,
                idx.len(),
            );
            let formula_targets = formulas[*si].as_ref().map(|b| b.targets(key));
            let (n_models, n_slots) = (copy.n_models(), copy.n_slots());
            let run_rows = ChunkOut::run_rows(spec, n_models, n_slots);
            let mut rows = FeatureRows::pooled();
            let mut off = 0;
            while off < idx.len() {
                let run = &idx[off..idx.len().min(off + run_rows)];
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
            }
            None
        };
    if par() {
        work.par_iter().find_map_first(replay)
    } else {
        work.iter().find_map(replay)
    }
}
