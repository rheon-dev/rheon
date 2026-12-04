//! The state-cap pre-pass (review 584, P5-1): a chunk whose rows would take
//! a state the data sizes past its cap is refused whole, before any stream
//! learns, so the bank is left as it was, as the window ring's pre-pass
//! leaves it (`Stream::window_prepass`). Each group whose rows could pass the
//! cap, by the most a row adds ([`Stream::could_pass_state_cap`]), runs them
//! first on a copy of its state, which is dropped: only near the cap does a
//! group pay for the copy. The rows held for their labels (`embargo`, a
//! formula target, `label_clock`) are checked the same way against a
//! `max_state_bytes` the spec gives (review 584, P4a-8), and under `embargo`
//! against `max_held_rows` (task H): the copy runs the release rule itself,
//! so the bound is held by the one rule that holds and releases the rows. A spec that closes
//! its groups on a session change is replayed span by span, a fresh stream
//! at each boundary, as the run does. When a `prior_from` child is at risk,
//! its ancestor specs are replayed on copies in topological layer order first
//! so the child copy receives the chunk's exact parent priors. Only a
//! `compare` (`seqtest`) spec is not replayed here: its inputs depend on the
//! compared specs' assembled residuals; there the run's own refusal stops the
//! bank, and the state saved before the chunk loads under a larger cap.
use super::*;
use refusals::over_state_cap_before;

/// Whether a spec's chunk can be replayed on a copy before it is learned:
/// every spec except `compare` (`seqtest`), whose inputs depend on assembled
/// residuals of other specs.
pub(super) fn runs(derived: &SpecDerived) -> bool {
    derived.compare.is_none()
}

/// Replay one group of a `prior_from` ancestor spec on a cloned stream copy,
/// capturing its pre/post coefficients for downstream at-risk children.
#[allow(clippy::too_many_arguments)]
fn replay_parent_copy(
    spec: &Spec,
    cfg: &ClockCfg,
    sc: &SpecColumns,
    formula_targets: Option<crate::stream::FormulaTargets<'_>>,
    prior_rows: Option<&PriorRows>,
    key: &GroupKey,
    idx: &[usize],
    base: usize,
    stream: &Stream,
    width: usize,
) -> Option<ParentCapture> {
    let gh = crate::stream::draw_group_hash(spec, key);
    let mut copy = Stream::restore_owned_for(spec, gh, stream.save()).ok()?;
    let bounds = match (spec.closes_on_session(), sc.session.as_deref()) {
        (true, Some(sess)) => {
            super::session_bounds(&copy, sess, sc.weight.as_deref(), idx.len(), base)
        }
        _ => Vec::new(),
    };
    let coef_at = crate::stream::last_accepted_for_chunk(
        &copy,
        cfg,
        &sc.features,
        sc.clock.as_ref(),
        sc.session.as_deref(),
        sc.weight.as_deref(),
        &bounds,
        base,
        idx.len(),
    );
    let (n_models, n_slots) = (copy.n_models(), copy.n_slots());
    let run_rows = ChunkOut::run_rows(spec, n_models, n_slots);
    let mut rows = FeatureRows::pooled();
    let mut capture = ParentCapture::new(width);
    let mut off = 0;
    let mut next_bound = 0;
    while off < idx.len() {
        if bounds.get(next_bound) == Some(&off) {
            next_bound += 1;
            copy = Stream::new_for(spec, gh).ok()?;
        }
        let end = bounds.get(next_bound).copied().unwrap_or(idx.len());
        let run = &idx[off..end.min(off + run_rows)];
        let mut out = run_buffers(None, spec, n_models, n_slots, run.len());
        sc.features.rows_into(&mut rows, base + off, run.len());
        let prior_in = prior_rows.map(|p| p.view(base + off));
        copy.process_chunk_with_prior(
            spec,
            cfg,
            &rows,
            &sc.targets,
            sc.clock.as_ref(),
            sc.label.as_ref(),
            sc.session.as_deref(),
            sc.weight.as_deref(),
            run,
            base + off,
            &mut out,
            coef_at,
            formula_targets,
            prior_in,
            Some(&mut capture),
        )
        .ok()?;
        copy.remember_last(&out);
        off += run.len();
    }
    Some(capture)
}

/// The refusal of the first group whose copy passes its cap, if any.
#[allow(clippy::too_many_arguments)]
pub(super) fn refusal(
    work: &[(usize, &GroupKey, &[usize], usize, &mut Stream)],
    specs: &[Spec],
    derived: &[SpecDerived],
    layers: &[Vec<usize>],
    layouts: &[Layout<'_>],
    n: usize,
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

    // Only when a `prior_from` child is actually at risk do we replay its
    // transitive parent specs on copies to produce exact chunk priors.
    let mut need_parent_prior = vec![false; specs.len()];
    let mut need_gathered = vec![false; specs.len()];
    for (si, _, idx, _, stream) in work {
        if at_risk(*si, idx.len(), stream) && derived[*si].prior_parent.is_some() {
            need_gathered[*si] = true;
            let mut cur = derived[*si].prior_parent;
            while let Some(pi) = cur {
                need_parent_prior[pi] = true;
                if derived[pi].prior_parent.is_some() {
                    need_gathered[pi] = true;
                }
                cur = derived[pi].prior_parent;
            }
        }
    }
    let mut gathered_priors: Vec<Option<PriorRows>> = (0..specs.len()).map(|_| None).collect();
    if need_parent_prior.iter().any(|&b| b) {
        let mut parent_priors: Vec<Option<(Vec<f64>, Vec<f64>)>> =
            (0..specs.len()).map(|_| None).collect();
        for layer in layers {
            for &si in layer {
                if need_gathered[si]
                    && let Some(pi) = derived[si].prior_parent
                    && let Some((pre_c, post_c)) = parent_priors[pi].as_ref()
                {
                    let width =
                        specs[si].m() * (specs[si].k() + usize::from(specs[si].fit_intercept));
                    gathered_priors[si] =
                        Some(prior::gather_prior_rows(pre_c, post_c, width, layouts[si]));
                }
            }
            for &si in layer {
                if !need_parent_prior[si] {
                    continue;
                }
                let spec = &specs[si];
                let width = spec.m() * (spec.k() + usize::from(spec.fit_intercept));
                let prior_rows = gathered_priors[si].as_ref().or(cols[si].prior.as_ref());
                let capture_item = |(_, key, idx, base, stream): &&(
                    usize,
                    &GroupKey,
                    &[usize],
                    usize,
                    &mut Stream,
                )| {
                    replay_parent_copy(
                        spec,
                        &cfgs[si],
                        &cols[si],
                        formulas[si].as_ref().map(|b| b.targets(key)),
                        prior_rows,
                        key,
                        idx,
                        *base,
                        stream,
                        width,
                    )
                };
                let items: Vec<_> = work.iter().filter(|w| w.0 == si).collect();
                let caps: Vec<ParentCapture> = if par() {
                    items.par_iter().filter_map(capture_item).collect()
                } else {
                    items.iter().filter_map(capture_item).collect()
                };
                parent_priors[si] = Some(prior::scatter_parent_captures(&caps, n, width));
            }
        }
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
            // `max_held_rows` is read from the run's own peak (`held_peak`).
            let row_by_row = stream.held_bytes_could_pass(spec, idx.len());
            let sc = &cols[*si];
            let prior_rows = gathered_priors[*si].as_ref().or(sc.prior.as_ref());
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
                let prior_in = prior_rows.map(|p| p.view(*base + off));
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
                    prior_in,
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
                if let Some((held, max)) = copy.held_rows_past_bound(spec) {
                    return Some(refusals::over_held_rows(spec, key, held, max, true));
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
