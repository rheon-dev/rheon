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
    copy.counter_run = crate::stream::CounterRun::Copy;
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
            copy.counter_run = crate::stream::CounterRun::Copy;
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

/// Where a group's copy passed its cap: after the row at this position of
/// its rows, or within the run of several rows that starts there.
enum Pass {
    Row(usize),
    Run(usize),
}

/// The refusal of the group whose copy passes its cap at the chunk's first
/// row, if any, the spec's index breaking a tie on one row.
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
            && (stream.could_pass_state_cap(rows)
                || stream.held_rows_could_pass(&specs[si], rows)
                || stream.counter_could_pass_chunk(&specs[si], rows))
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

    // One group's copy, run as the run runs it, rows from position `by_row`
    // on one at a time: where it passed its cap, and the refusal; `Ok(None)`
    // where it passes none, `Err(())` where the copy cannot run (the run's
    // own check names that).
    let run_copy = |si: usize,
                    key: &GroupKey,
                    idx: &[usize],
                    base: usize,
                    stream: &Stream,
                    by_row: usize|
     -> Result<Option<(Pass, PolarsError)>, ()> {
        let spec = &specs[si];
        let sc = &cols[si];
        let prior_rows = gathered_priors[si].as_ref().or(sc.prior.as_ref());
        let gh = crate::stream::draw_group_hash(spec, key);
        let mut copy = Stream::restore_owned_for(spec, gh, stream.save()).map_err(|_| ())?;
        copy.counter_run = crate::stream::CounterRun::Copy;
        // A session close splits the rows as the run splits them: the
        // span before each boundary, then a fresh stream's rows.
        let bounds = match (spec.closes_on_session(), sc.session.as_deref()) {
            (true, Some(sess)) => {
                super::session_bounds(&copy, sess, sc.weight.as_deref(), idx.len(), base)
            }
            _ => Vec::new(),
        };
        let coef_at = crate::stream::last_accepted_for_chunk(
            &copy,
            &cfgs[si],
            &sc.features,
            sc.clock.as_ref(),
            sc.session.as_deref(),
            sc.weight.as_deref(),
            &bounds,
            base,
            idx.len(),
        );
        let formula_targets = formulas[si].as_ref().map(|b| b.targets(key));
        let (n_models, n_slots) = (copy.n_models(), copy.n_slots());
        let run_rows = ChunkOut::run_rows(spec, n_models, n_slots);
        let mut rows = FeatureRows::pooled();
        let mut off = 0;
        let mut next_bound = 0;
        while off < idx.len() {
            if bounds.get(next_bound) == Some(&off) {
                next_bound += 1;
                copy = Stream::new_for(spec, gh).map_err(|_| ())?;
                copy.counter_run = crate::stream::CounterRun::Copy;
            }
            let end = bounds.get(next_bound).copied().unwrap_or(idx.len());
            let len = if off >= by_row {
                1
            } else {
                run_rows.min(by_row - off)
            };
            let run = &idx[off..end.min(off + len)];
            let mut out = run_buffers(None, spec, n_models, n_slots, run.len());
            sc.features.rows_into(&mut rows, base + off, run.len());
            let prior_in = prior_rows.map(|p| p.view(base + off));
            copy.process_chunk_with_prior(
                spec,
                &cfgs[si],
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
                None,
            )
            .map_err(|_| ())?;
            copy.remember_last(&out);
            let at = off;
            off += run.len();
            if copy.window_over_budget().is_some() {
                return Err(());
            }
            let refused = if let Some(o) = copy.group_over() {
                Some(refusals::over_counter(
                    spec,
                    key,
                    &o,
                    refusals::CapFound::BeforeLearning,
                ))
            } else if let Some((bytes, cap, owner)) = copy.state_over_cap() {
                Some(over_state_cap_before(spec, key, bytes, cap, owner))
            } else if let Some((held, max)) = copy.held_rows_past_bound(spec) {
                Some(refusals::over_held_rows(spec, key, held, max, true))
            } else {
                copy.held_rows_over(spec).map(|(bytes, cap)| {
                    over_state_cap_before(
                        spec,
                        key,
                        bytes,
                        cap,
                        crate::stream::StateCapOwner::HeldRows,
                    )
                })
            };
            if let Some(e) = refused {
                let pass = if run.len() == 1 {
                    Pass::Row(at)
                } else {
                    Pass::Run(at)
                };
                return Ok(Some((pass, e)));
            }
        }
        Ok(None)
    };
    // The chunk's row at which each group's copy first passes its cap, and
    // its refusal. Where the copy ran a run of several rows and passed
    // within it, only that run is run again a row at a time, on a fresh
    // copy, so the row is the one a run cut anywhere names (hard rule 3):
    // a cost paid only on a refusal (review 2026-12-05, IMP-19 (2)).
    type Refused = (usize, usize, PolarsError);
    let replay = |(si, key, idx, base, stream): &(
        usize,
        &GroupKey,
        &[usize],
        usize,
        &mut Stream,
    )|
     -> Option<Refused> {
        let spec = &specs[*si];
        if !at_risk(*si, idx.len(), stream) {
            return None;
        }
        // The rows held for their labels rise and fall within a run, so
        // near their cap the copy runs a row at a time and is read after
        // each: the refusal is then the same at any chunking.
        // `max_held_rows` is read from the run's own peak (`held_peak`).
        let by_row = if stream.held_bytes_could_pass(spec, idx.len()) {
            0
        } else {
            usize::MAX
        };
        let (pos, e) = match run_copy(*si, key, idx, *base, stream, by_row).ok()?? {
            (Pass::Row(pos), e) => (pos, e),
            // Row by row the copy passes at a row of that run; were it to
            // pass none, the run's own refusal stands, at the run's start.
            (Pass::Run(from), e) => match run_copy(*si, key, idx, *base, stream, from) {
                Ok(Some((Pass::Row(pos), e))) => (pos, e),
                _ => (from, e),
            },
        };
        Some((idx[pos], *si, e))
    };
    let first = |a: Refused, b: Refused| if (b.0, b.1) < (a.0, a.1) { b } else { a };
    let found = if par() {
        work.par_iter().filter_map(replay).reduce_with(first)
    } else {
        work.iter().filter_map(replay).reduce(first)
    };
    found.map(|(_, _, e)| e)
}
