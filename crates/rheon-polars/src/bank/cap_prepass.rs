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
//! at each boundary, as the run does.
//!
//! A spec whose rows read other specs' rows -- a `prior_from` child, which
//! reads its parent's coefficients, and a `compare` (`seqtest`) spec, which
//! reads its two sides' residuals -- is at risk with inputs the run makes
//! only as earlier layers learn. So before its copy runs, the specs it reads
//! are replayed on copies, in the run's layer order and by the run's own
//! `process`, captured and assembled as the run captures and assembles
//! them: the copy reads the chunk's own priors and residuals. Only the
//! groups whose rows an at-risk spec reads are replayed, and through them,
//! transitively, the groups those read (review 2026-12-05, PERF-04 (3)).
//! The run's own checks stay behind it, for a case the estimate misses.
use super::*;
use refusals::over_state_cap_before;
use std::sync::Arc;

/// Whether a group's rows could take its state past its cap, by the O(1)
/// eviction-free bound.
pub(super) fn at_risk(spec: &Spec, stream: &Stream, rows: usize) -> bool {
    stream.could_pass_state_cap(rows)
        || stream.held_rows_could_pass(spec, rows)
        || stream.counter_could_pass_chunk(spec, rows)
}

/// Whether a group's rows could take its state past its cap, tightened by the
/// sound O(n) clock-stamp shadow pre-filter when the O(1) bound trips.
#[inline]
pub(super) fn at_risk_chunk(
    spec: &Spec,
    cfg: &ClockCfg,
    stream: &Stream,
    sc: &SpecColumns,
    base: usize,
    rows: usize,
) -> bool {
    // O(1) fast-path skip: if the eviction-free upper bound cannot pass any
    // cap, return immediately without entering the O(n) shadow helper.
    if !at_risk(spec, stream, rows) {
        return false;
    }
    stream.chunk_cap_at_risk_with(
        spec,
        cfg,
        sc.clock.as_deref(),
        sc.session.as_deref(),
        Some(&sc.features),
        sc.weight.as_deref(),
        base,
        rows,
    )
}

/// The specs whose rows spec `d`'s rows read: its `prior_from` parent and
/// the two sides it compares.
fn inputs(d: &SpecDerived) -> impl Iterator<Item = usize> {
    d.prior_parent
        .into_iter()
        .chain(d.compare.into_iter().flat_map(|(a, b)| [a, b]))
}

/// What the replay set in place of the specs' own columns, to be put back:
/// each reader's prior and each comparison's targets as they were.
#[derive(Default)]
struct Saved {
    priors: Vec<(usize, Option<Arc<PriorRows>>)>,
    targets: Vec<(usize, Vec<Vec<f64>>)>,
}

/// The inputs of every at-risk spec that reads other specs, made on copies:
/// the specs it reads (and the specs those read) are replayed, layer by
/// layer, over the groups whose rows are read, and each reader's prior and
/// targets set from them in `cols`, as the run sets them between layers.
/// Returns what it replaced, and per spec whether its inputs could not be
/// made (a compared side whose output could not be assembled, or a field
/// it lacks): such a spec's copy is not run, and the run's own check
/// stands.
#[allow(clippy::too_many_arguments)]
fn replay_inputs(
    work: &[(usize, &GroupKey, &[usize], usize, &mut Stream)],
    risky: &[bool],
    specs: &[Spec],
    derived: &[SpecDerived],
    layers: &[Vec<usize>],
    layouts: &[Layout<'_>],
    n: usize,
    cfgs: &[ClockCfg],
    cols: &mut [SpecColumns],
    formulas: &[Option<FormulaBundle>],
    input_rows: &crate::arrow::InputRows,
    clock_dtypes: &[Option<crate::stream::ClockDtype>],
) -> (Saved, Vec<bool>) {
    let s = specs.len();
    // The chunk rows of each spec an at-risk reader reads, and from them
    // the groups replayed: a reader's whole group is replayed, so all its
    // rows are read in turn from the specs it reads.
    let mut read: Vec<Option<Vec<bool>>> = (0..s).map(|_| None).collect();
    let mark = |read: &mut Vec<Option<Vec<bool>>>, si: usize, rows: &[usize]| {
        for p in inputs(&derived[si]) {
            let v = read[p].get_or_insert_with(|| vec![false; n]);
            for &r in rows {
                v[r] = true;
            }
        }
    };
    let mut checked = vec![false; s];
    for (w, &r) in work.iter().zip(risky) {
        if r {
            checked[w.0] = true;
            mark(&mut read, w.0, w.2);
        }
    }
    let mut replayed: Vec<Vec<usize>> = (0..s).map(|_| Vec::new()).collect();
    for layer in layers.iter().rev() {
        for &si in layer {
            let Some(v) = read[si].take() else {
                continue;
            };
            for (wi, w) in work.iter().enumerate() {
                if w.0 == si && w.2.iter().any(|&r| v[r]) {
                    replayed[si].push(wi);
                    mark(&mut read, si, w.2);
                }
            }
        }
    }
    let compared: Vec<bool> = (0..s)
        .map(|si| {
            derived
                .iter()
                .any(|d| d.compare.is_some_and(|(a, b)| a == si || b == si))
        })
        .collect();

    let mut saved = Saved::default();
    let mut unknown = vec![false; s];
    let mut priors: Vec<Option<Arc<PriorRows>>> = (0..s).map(|_| None).collect();
    let mut out: Vec<Option<StructArray>> = (0..s).map(|_| None).collect();
    let mut spares = Spares::default();
    for layer in layers {
        // Each reader's inputs, from the layers before, as the run sets them.
        for &si in layer {
            if !(checked[si] || !replayed[si].is_empty()) {
                continue;
            }
            if inputs(&derived[si]).any(|p| unknown[p]) {
                unknown[si] = true;
                continue;
            }
            if let Some(pi) = derived[si].prior_parent {
                let prior = priors[pi].clone();
                let old = std::mem::replace(&mut cols[si].prior, prior);
                saved.priors.push((si, old));
            }
            if let Some((a, b)) = derived[si].compare {
                let targets = (out[a].is_some() && out[b].is_some())
                    .then(|| compare_targets(&specs[si], (a, b), &out, layouts[si]).ok())
                    .flatten();
                match targets {
                    Some(t) => {
                        let old = std::mem::replace(&mut cols[si].targets, t);
                        saved.targets.push((si, old));
                    }
                    None => unknown[si] = true,
                }
            }
        }
        // The layer's replayed groups, on copies, through the run's own
        // `process`: captured where a child reads them, kept as runs where
        // a comparison does.
        let mut copies: Vec<(usize, &GroupKey, &[usize], usize, Stream)> = Vec::new();
        for &si in layer {
            if unknown[si] {
                continue;
            }
            for &wi in &replayed[si] {
                let (si, key, idx, base, stream) = &work[wi];
                let gh = crate::stream::draw_group_hash(&specs[*si], key);
                match Stream::restore_owned_for(&specs[*si], gh, stream.save()) {
                    Ok(mut copy) => {
                        // A copy reads its group's counter after each run
                        // and stops at the row that passes its line.
                        copy.counter_run = crate::stream::CounterRun::Copy;
                        copies.push((*si, *key, *idx, *base, copy))
                    }
                    Err(_) => unknown[*si] = true,
                }
            }
        }
        if copies.is_empty() {
            continue;
        }
        let w: Vec<(usize, &GroupKey, &[usize], usize, &mut Stream)> = copies
            .iter_mut()
            .filter(|c| !unknown[c.0])
            .map(|(si, key, idx, base, stream)| (*si, *key, *idx, *base, stream))
            .collect();
        let mut no_sinks: Vec<Option<Sink<'_>>> = (0..s).map(|_| None).collect();
        let (runs, _, _, left, caps, _) = process(
            w,
            specs,
            derived,
            cfgs,
            cols,
            formulas,
            input_rows,
            &mut no_sinks,
            &mut spares,
        );
        for o in left {
            spares.give(o);
        }
        // A run that passed a cap ends its group's runs there, as in the
        // run; the rows before it stand, and the group's own copy, at risk
        // itself, names the refusal.
        let mut rows: Vec<Vec<Box<ChunkOut>>> = (0..s).map(|_| Vec::new()).collect();
        for (si, r) in runs.into_iter().flatten() {
            if let Ok(o) = r {
                rows[si].push(o);
            }
        }
        let mut layer_caps: Vec<Vec<ParentCapture>> = (0..s).map(|_| Vec::new()).collect();
        for (si, cap) in caps {
            layer_caps[si].push(cap);
        }
        for &si in layer {
            if replayed[si].is_empty() || unknown[si] {
                continue;
            }
            if derived[si].is_prior_parent {
                let width = specs[si].m() * (specs[si].k() + usize::from(specs[si].fit_intercept));
                priors[si] = Some(Arc::new(prior::scatter_parent_captures(
                    &layer_caps[si],
                    n,
                    width,
                )));
            }
        }
        let assembled = assemble_phase(
            specs,
            derived,
            n,
            &mut rows,
            &mut out,
            clock_dtypes,
            |si| compared[si] && !replayed[si].is_empty() && !unknown[si],
            &mut spares,
        );
        if assembled.is_err() {
            for &si in layer {
                if compared[si] && out[si].is_none() {
                    unknown[si] = true;
                }
            }
        }
    }
    (saved, unknown)
}

/// A chunk's refusal: the row it comes at, its spec's index, and the error.
pub(super) type Refused = (usize, usize, PolarsError);

/// Where a group's copy passed its cap: after the row at this position of
/// its rows, or within the run of several rows that starts there.
enum Pass {
    Row(usize),
    Run(usize),
}

/// The refusal of the group whose copy passes its cap at the chunk's first
/// row, if any, the spec's index breaking a tie on one row. Where none
/// passes, per group of `work` whether its copy ran the whole chunk within
/// its caps: only such a group's run may skip reading its counter for the
/// line ([`crate::stream::CounterRun::Checked`]).
///
/// `window` is what the window's pre-pass found: the groups whose snapshots
/// may grow past a refusing `window_budget`, which only a copy can tell
/// ([`crate::stream::Prepass::Unsure`]), and the refusal of a group it could
/// tell of. Such a refusal comes before any cap's, so with one only the
/// groups that may name an earlier row are run.
///
/// `cols` is the run's: a reader's prior and targets are set in it from
/// the replay while the copies run, and put back before this returns.
#[allow(clippy::too_many_arguments)]
pub(super) fn refusal(
    work: &[(usize, &GroupKey, &[usize], usize, &mut Stream)],
    (unsure, over): (&[bool], Option<Refused>),
    specs: &[Spec],
    derived: &[SpecDerived],
    layers: &[Vec<usize>],
    layouts: &[Layout<'_>],
    n: usize,
    cfgs: &[ClockCfg],
    cols: &mut [SpecColumns],
    formulas: &[Option<FormulaBundle>],
    input_rows: &crate::arrow::InputRows,
    clock_dtypes: &[Option<crate::stream::ClockDtype>],
) -> Result<Vec<bool>, PolarsError> {
    let risky: Vec<bool> = work
        .iter()
        .zip(unsure)
        .map(|((si, _, idx, base, stream), &unsure)| {
            unsure
                || over.is_none()
                    && at_risk_chunk(
                        &specs[*si],
                        &cfgs[*si],
                        stream,
                        &cols[*si],
                        *base,
                        idx.len(),
                    )
        })
        .collect();
    if !risky.iter().any(|&r| r) {
        return over.map_or(Ok(vec![false; work.len()]), |(_, _, e)| Err(e));
    }
    let reads = |si: usize| inputs(&derived[si]).next().is_some();
    let (saved, unknown) = if work.iter().zip(&risky).any(|(w, &r)| r && reads(w.0)) {
        replay_inputs(
            work,
            &risky,
            specs,
            derived,
            layers,
            layouts,
            n,
            cfgs,
            cols,
            formulas,
            input_rows,
            clock_dtypes,
        )
    } else {
        (Saved::default(), vec![false; specs.len()])
    };
    let found = first_refusal(work, &risky, over, &unknown, specs, cfgs, cols, formulas);
    for (si, prior) in saved.priors {
        cols[si].prior = prior;
    }
    for (si, targets) in saved.targets {
        cols[si].targets = targets;
    }
    found
}

/// The refusal of the first row any at-risk group's copy passes its cap
/// at, its inputs, where it reads other specs, as `cols` holds them; where
/// none passes, which groups' copies ran the chunk clean. `over` is a
/// refusal already found, which stands unless a copy's comes first.
#[allow(clippy::too_many_arguments)]
fn first_refusal(
    work: &[(usize, &GroupKey, &[usize], usize, &mut Stream)],
    risky: &[bool],
    over: Option<Refused>,
    unknown: &[bool],
    specs: &[Spec],
    cfgs: &[ClockCfg],
    cols: &[SpecColumns],
    formulas: &[Option<FormulaBundle>],
) -> Result<Vec<bool>, PolarsError> {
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
        let gh = crate::stream::draw_group_hash(spec, key);
        let returns_grouped =
            super::refit_release::returns_reservations(spec, &cfgs[si]) && spec.group.is_some();
        let mut copy = Stream::restore_owned_for(spec, gh, stream.save()).map_err(|_| ())?;
        copy.counter_run = crate::stream::CounterRun::Copy;
        copy.set_refit_returned(returns_grouped);
        // A session close splits the rows as the run splits them: the
        // span before each boundary, then a fresh stream's rows.
        let bounds = super::starts(
            &super::segments(
                stream,
                spec,
                sc.session.as_deref(),
                sc.weight.as_deref(),
                idx,
                base,
            ),
            idx.len(),
        );
        let coef_at = crate::stream::last_accepted_for_chunk(
            &copy,
            &cfgs[si],
            &sc.features,
            sc.clock.as_deref(),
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
                copy.set_refit_returned(returns_grouped);
            }
            let end = bounds.get(next_bound).copied().unwrap_or(idx.len());
            let len = if off >= by_row {
                1
            } else {
                run_rows.min(by_row - off)
            };
            let run = &idx[off..end.min(off + len)];
            // Every run takes a row, so the loop ends: a run of none would
            // leave `off` where it was for ever.
            debug_assert!(!run.is_empty(), "a pre-pass run took no row");
            let mut out = run_buffers(None, spec, n_models, n_slots, run.len());
            sc.features.rows_into(&mut rows, base + off, run.len());
            let prior_in = sc.prior.as_deref().map(|p| p.view(run));
            copy.process_chunk_with_prior(
                spec,
                &cfgs[si],
                &rows,
                &sc.targets,
                sc.clock.as_deref(),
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
                sc.learnable.as_deref(),
            )
            .map_err(|_| ())?;
            copy.remember_last(&out);
            let at = off;
            off += run.len();
            let refused = if let Some((bytes, cadence)) = copy.window_over_budget() {
                Some(refusals::over_budget(
                    spec,
                    key,
                    bytes,
                    cadence,
                    Some(idx[at]),
                ))
            } else if let Some(o) = copy.group_over() {
                Some(refusals::over_counter(
                    spec,
                    key,
                    &o,
                    refusals::CapFound::BeforeLearning,
                ))
            } else if let Some((bytes, cap, owner)) = copy.state_over_cap(spec) {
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
    // Per group: `Ok(true)` where its copy ran the chunk within its caps,
    // `Ok(false)` where no copy ran it, `Err` its refusal.
    let replay = |((si, key, idx, base, stream), &risky): (
        &(usize, &GroupKey, &[usize], usize, &mut Stream),
        &bool,
    )|
     -> Result<bool, Refused> {
        let spec = &specs[*si];
        if !risky || unknown[*si] {
            return Ok(false);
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
        let (pos, e) = match run_copy(*si, key, idx, *base, stream, by_row) {
            Ok(None) => return Ok(true),
            Err(()) => return Ok(false),
            Ok(Some((Pass::Row(pos), e))) => (pos, e),
            // Row by row the copy passes at a row of that run; were it to
            // pass none, the run's own refusal stands, at the run's start.
            Ok(Some((Pass::Run(from), e))) => match run_copy(*si, key, idx, *base, stream, from) {
                Ok(Some((Pass::Row(pos), e))) => (pos, e),
                _ => (from, e),
            },
        };
        Err((idx[pos], *si, e))
    };
    let each: Vec<Result<bool, Refused>> = if par() {
        work.par_iter().zip(risky.par_iter()).map(replay).collect()
    } else {
        work.iter().zip(risky).map(replay).collect()
    };
    let mut clean = Vec::with_capacity(each.len());
    let mut found = over;
    for r in each {
        match r {
            Ok(c) => clean.push(c),
            Err(b) => {
                clean.push(false);
                found = Some(match found {
                    Some(a) if (a.0, a.1) <= (b.0, b.1) => a,
                    _ => b,
                });
            }
        }
    }
    match found {
        Some((_, _, e)) => Err(e),
        None => Ok(clean),
    }
}

impl Bank {
    /// Whether `cap_prepass::refusal` would mark spec `spec_idx`'s group as
    /// at risk for a chunk of `rows` rows with `clock` and `session`.
    pub fn cap_prepass_at_risk(
        &self,
        spec_idx: usize,
        clock: Option<&crate::ClockCol>,
        session: Option<&[u64]>,
        rows: usize,
    ) -> bool {
        let spec = &self.specs[spec_idx];
        let cfg = &self.clock_cfgs[spec_idx];
        if self.states[spec_idx].is_empty() {
            let Ok(stream) = Stream::new_for(spec, 0) else {
                return true;
            };
            return stream.chunk_cap_at_risk(spec, cfg, clock, session, 0, rows);
        }
        self.states[spec_idx]
            .values()
            .any(|stream| stream.chunk_cap_at_risk(spec, cfg, clock, session, 0, rows))
    }
}
