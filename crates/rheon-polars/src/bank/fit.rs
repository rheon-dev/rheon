//! Chunked `fit_predict` and `predict` execution for [`Bank`].

use super::*;
use crate::stream::Prepass;

impl Bank {
    /// Run every spec over one chunk; returns one struct column per spec.
    /// Chunks must arrive in stream order within each group.
    ///
    /// # Errors
    ///
    /// Each names the spec and the column: `ColumnNotFound` for a column a
    /// spec reads that the frame has not got (and what it has);
    /// `ComputeError` for a target, feature, clock or weight column that is
    /// not numeric (a temporal column is refused in every role but the
    /// clock, which reads it in integer nanoseconds, docs/PLAN.md task 88;
    /// a time of day is no clock), a clock with a null or non-finite value, a finite
    /// negative weight, or a group's clock running backwards with
    /// `restart_after_step_back` unset; `Duplicate` for a spec named like an
    /// input column, which its struct would replace; and a window whose
    /// snapshots the chunk would take past a refusing `window_budget`
    /// (`ComputeError`, naming the ring's size and its cadence), found by
    /// replaying the chunk's clock schedule on the rings before any row is
    /// learned. A refused chunk leaves the bank exactly as it was -- no state
    /// is updated, no new group is kept -- so the corrected chunk can be
    /// fed. The exception is a window past its budget under `drift_action =
    /// "reset"`, whose resets the replay cannot foresee: that is found as
    /// the rows are learned, so the chunk is refused after some of it has
    /// been, and every later `fit_predict`, `predict` and `save_bytes` is
    /// refused rather than go on from there. And, on the first call only, a
    /// `RHEON_MAX_THREADS` that is not a count of threads.
    pub fn fit_predict(&mut self, df: &DataFrame) -> PolarsResult<Vec<Column>> {
        self.fit_predict_from(df, 0)
    }

    /// [`Self::fit_predict`] for rows `row_base..` of a longer input: an
    /// error names the input's row, not the chunk's (task 120). The chunked
    /// surfaces -- the plan form, `fit`, the CLI -- pass the rows they have
    /// fed before this chunk.
    pub fn fit_predict_from(
        &mut self,
        df: &DataFrame,
        row_base: usize,
    ) -> PolarsResult<Vec<Column>> {
        self.fit_predict_from_with(df, row_base, false)
    }

    /// [`Self::fit_predict_from`], with `learn_only` saying the run keeps
    /// no prediction (`ModelBank.fit`, the command line's `--no-output`):
    /// then a spec whose embargo does not cover its formula targets'
    /// longest forward window runs, learning each row once its window
    /// closes, where a run that keeps predictions refuses it (docs/PLAN.md
    /// task 104). A parameter of the call, never state: a flag on the bank
    /// could be left set when a concurrent `predict` held the bank (review
    /// R2, P1).
    pub fn fit_predict_from_with(
        &mut self,
        df: &DataFrame,
        row_base: usize,
        learn_only: bool,
    ) -> PolarsResult<Vec<Column>> {
        self.fit_predict_rows(df, crate::arrow::InputRows::from_base(row_base), learn_only)
    }

    /// [`Self::fit_predict_from_with`] for the input rows `rows` names, one
    /// a row of `df`: the rows a filter kept from a chunk of the input, such
    /// as the command line's `--skip-learned`, whose errors then name each
    /// row's place in the input rather than among the rows kept (review
    /// P12).
    pub fn fit_predict_rows(
        &mut self,
        df: &DataFrame,
        rows: crate::arrow::InputRows,
        learn_only: bool,
    ) -> PolarsResult<Vec<Column>> {
        // Before the frame is cast: a broken bank refuses the chunk whatever
        // is in it, and a column error would otherwise hide that and the cast
        // would be work thrown away (review 2026-09-17, second pass).
        self.refuse_if_broken()?;
        let chunk = crate::arrow::chunk_from_frame_rows(df, &self.specs, rows)?;
        let arrays = self.fit_predict_arrow_with(&chunk, learn_only)?;
        named_columns(&self.specs, arrays)
    }

    /// [`Self::fit_predict`] over Arrow, for a caller holding Arrow arrays
    /// and no polars frame to put them in: one struct array per spec, in
    /// spec order, with the same fields in the same order as the struct
    /// column the polars pair returns. The models, the state and the values
    /// are the same. [`Self::fit_predict`] is this method between
    /// [`crate::chunk_from_frame`], where every dtype decision about a frame is
    /// made, and naming each struct after its spec.
    pub fn fit_predict_arrow(&mut self, chunk: &ArrowChunk) -> PolarsResult<Vec<StructArray>> {
        self.fit_predict_arrow_with(chunk, false)
    }

    /// Why a run that keeps its predictions would be refused before its
    /// first row: a spec whose formula target looks further ahead than its
    /// embargo covers (docs/PLAN.md task 104). `None` when every embargo
    /// covers its longest forward window. A run that keeps no prediction,
    /// and a scoring run, are never refused for it.
    /// [`crate::RunConfig::validate`] asks, so a dry run says what the
    /// first chunk would.
    pub fn fit_predict_refusal(&self) -> Option<&str> {
        self.short_embargo
            .iter()
            .flatten()
            .next()
            .map(String::as_str)
    }

    /// [`Self::fit_predict_arrow`] with `learn_only` as
    /// [`Self::fit_predict_from_with`] takes it.
    pub fn fit_predict_arrow_with(
        &mut self,
        chunk: &ArrowChunk,
        learn_only: bool,
    ) -> PolarsResult<Vec<StructArray>> {
        self.refuse_if_broken()?;
        if !learn_only && let Some(why) = self.fit_predict_refusal() {
            polars_bail!(ComputeError: "{}", why);
        }
        // The clock column's type, as first seen: what the clock fields
        // come out as, kept in the state for `last_row` (task 152), and
        // another number type refused (task 200). Kept only once the chunk
        // is taken: a refused chunk changes nothing.
        let (merged, kept_clocks) = self.clock_forms(chunk)?;
        // The key columns' forms, refused if another, kept as the clock's is.
        let keys = self.key_forms(chunk)?;
        // Everything parallel below -- the `par_iter`s here and the
        // per-instance ones in `Stream` -- runs on the bank's own pool
        // (pool.rs, `threads`), never on rayon's global one, whichever
        // thread calls.
        // The pool is asked for even by a call that will not use it, so that
        // a variable naming a size the system will not start is refused by
        // the first call, whatever its size.
        self.threads.pool()?;
        let out = if self.runs_inline(chunk.height()) {
            let _inline = crate::pool::Inline::enter();
            self.fit_predict_on_pool(chunk, &merged, &keys)?
        } else {
            self.threads
                .clone()
                .install(|| self.fit_predict_on_pool(chunk, &merged, &keys))?
        };
        self.clock_dtypes = kept_clocks;
        self.key_dtypes = keys;
        Ok(out)
    }

    /// Each spec's clock column's type in `chunk`, against the one the bank
    /// keeps from its first chunk (task 152): the types, with a spec's first
    /// now known, or the refusal of a number type that reads the clock
    /// another way (docs/PLAN.md task 200, [`crate::stream::ClockDtype::conflicts`])
    /// -- an integer clock after a float one or the other way round, or an
    /// integer clock of another width -- naming the spec, the column and
    /// both dtypes, as a key column of another form is refused. A chunk
    /// without the clock column says nothing here: its absence is another
    /// check's to name. Nor does one that holds no value of it -- no rows,
    /// or nulls alone, as a frame built with no dtypes has, its every column
    /// `Null` (review P10): it is neither refused nor kept, so a poll that
    /// found nothing does not pin the clock to `Float64` in the bank and its
    /// saved state. Its own clock fields come out in the type kept, or, with
    /// none kept, in the one it has.
    ///
    /// The second list is what the bank keeps once the chunk is taken.
    #[allow(clippy::type_complexity)]
    pub(super) fn clock_forms(
        &self,
        chunk: &ArrowChunk,
    ) -> PolarsResult<(
        Vec<Option<crate::stream::ClockDtype>>,
        Vec<Option<crate::stream::ClockDtype>>,
    )> {
        // The clock's kind against the spec's clock parameters and its
        // label column, for every chunk however it was built: a frame's
        // adapter says it first in its own words, and a raw Arrow chunk
        // meets the same rule here (review 584, P5-3). A float column is
        // the type a raw chunk gives no name for.
        for s in &self.specs {
            let Some(c) = s.clock.as_deref().filter(|c| chunk.has(c)) else {
                continue;
            };
            let dtype = chunk.clock_dtype(c).unwrap_or(DataType::Float64);
            crate::arrow::check_clock_scale(s, c, &dtype)?;
            if let Some(label) = s
                .label_clock
                .as_ref()
                .map(|l| l.column())
                .filter(|l| chunk.has(l))
            {
                let ldt = chunk.clock_dtype(label).unwrap_or(DataType::Float64);
                crate::arrow::check_label_dtype(s, label, &ldt, c, &dtype)?;
            }
        }
        let forms: Vec<_> = self
            .specs
            .iter()
            .zip(&self.clock_dtypes)
            .map(|(s, kept)| {
                let now = crate::stream::ClockDtype::of(
                    s.clock.is_some(),
                    s.clock
                        .as_deref()
                        .and_then(|c| chunk.clock_dtype(c))
                        .as_ref(),
                );
                let silent = s.clock.as_deref().is_some_and(|c| chunk.holds_no_value(c));
                match (kept, s.clock.as_deref()) {
                    (Some(was), Some(c)) if !silent && chunk.has(c) && was.conflicts(&now) => {
                        polars_bail!(ComputeError:
                            "spec {:?}: clock column {:?} was {} and is now {}, but a stream \
                             keeps the type its clock began with, since an integer clock steps in \
                             integers and writes its fields in its own width, a float clock \
                             steps in doubles, and a temporal clock in seconds. Cast the column \
                             back to {}.",
                            s.name,
                            c,
                            crate::arrow::dtype_name(&was.dtype()),
                            crate::arrow::dtype_name(&now.dtype()),
                            crate::arrow::dtype_name(&was.dtype())
                        )
                    }
                    (Some(was), _) => Ok((Some(was.clone()), Some(was.clone()))),
                    (None, _) if silent => Ok((Some(now), None)),
                    (None, _) => Ok((Some(now.clone()), Some(now))),
                }
            })
            .collect::<PolarsResult<_>>()?;
        Ok(forms.into_iter().unzip())
    }

    /// Each spec's key columns in `chunk`, against the forms the bank keeps
    /// (review round 4, N22): the forms, with a column the bank has not seen
    /// yet now known, or the refusal naming the spec, the column and both
    /// dtypes. A column the chunk has not got -- a session `predict` may
    /// leave out -- or one of nulls with no type of its own says nothing.
    pub(super) fn key_forms(&self, chunk: &ArrowChunk) -> PolarsResult<Vec<[Option<KeyDtype>; 2]>> {
        self.specs
            .iter()
            .zip(&self.key_dtypes)
            .map(|(spec, kept)| {
                let mut forms = kept.clone();
                let roles = [
                    (
                        "group",
                        spec.group.as_deref(),
                        "read some keys as other groups, or order them differently",
                    ),
                    (
                        "session",
                        spec.session.as_deref(),
                        "read some values as other sessions, and cut a session there",
                    ),
                ];
                for (slot, (role, column, cost)) in forms.iter_mut().zip(roles) {
                    let Some(now) = column.and_then(|c| chunk.key_form(c)) else {
                        continue;
                    };
                    match slot {
                        Some(was) if was.form != now.form => polars_bail!(ComputeError:
                            "spec {:?}: {} column {:?} was {} and is now {}, but the bank reads \
                             each value as its text, so 1 in an integer column and 1.0 in a \
                             float one differ, and a column of another type would {}. Cast the \
                             column back to {}.",
                            spec.name,
                            role,
                            column.unwrap_or(""),
                            key_dtype_label(&was.dtype),
                            key_dtype_label(&now.dtype),
                            cost,
                            key_dtype_label(&was.dtype)
                        ),
                        Some(_) => {}
                        None => *slot = Some(now),
                    }
                }
                Ok(forms)
            })
            .collect()
    }

    /// Whether spec `si`'s group keys are integers, ordered as numbers by
    /// [`key_cmp`]: its group column's form, as the bank keeps it (N22).
    pub(super) fn integer_keys(&self, si: usize) -> bool {
        integer_form(&self.key_dtypes[si])
    }

    pub(super) fn fit_predict_on_pool(
        &mut self,
        chunk: &ArrowChunk,
        clock_dtypes: &[Option<crate::stream::ClockDtype>],
        key_dtypes: &[[Option<KeyDtype>; 2]],
    ) -> PolarsResult<Vec<StructArray>> {
        // Section timings to stderr under RHEON_TIMING=1, read from
        // the environment once a process. This is how docs/PERFORMANCE.md's
        // numbers are made.
        let timing = crate::timing::timing_on();
        let t0 = std::time::Instant::now();
        let n = chunk.height();
        self.refuse_if_broken()?;
        self.refuse_name_clash(chunk.names())?;
        // Independent per spec, and each is a full pass over its columns, so
        // they run in parallel with each other. The
        // groups come first because they decide the layout the columns are
        // extracted in (P9).
        let (partitions, part_of) = groups::shared_group_indices(chunk, &self.specs)?;
        let groups: Vec<&Groups<'_>> = part_of.iter().map(|&u| &partitions[u]).collect();
        // `group_close = "monotone"` reads the keys in the column's own
        // order, not `GroupKey`'s lexicographic one, and refuses a chunk
        // whose keys are out of order -- before any model is touched, beside
        // the clock check below (E54). The order is the group column's form
        // (N22), which a mark is read in too: a column of another form, under
        // which `"9" > "10"` would let a closed group reopen, is refused
        // before here by `key_forms`.
        let integer_keys: Vec<bool> = key_dtypes.iter().map(integer_form).collect();
        for (si, spec) in self.specs.iter().enumerate() {
            if spec.closes_monotone() {
                check_monotone(
                    spec,
                    groups[si],
                    n,
                    integer_keys[si],
                    matches!(&key_dtypes[si][0], Some(k) if k.form == KeyForm::Text),
                    self.high_water[si].as_ref(),
                    chunk.rows(),
                )?;
            }
        }
        let layouts: Vec<Option<&[usize]>> = groups.iter().map(|g| g.layout()).collect();
        let t_group = t0.elapsed();
        let t1 = std::time::Instant::now();
        let par_transpose = transposes_in_parallel(&self.specs);
        let shared = SharedCols::of(chunk, &self.specs, &part_of, &layouts, false)?;
        let mut cols: Vec<SpecColumns> =
            map_range_maybe_par::<_, PolarsResult<_>>(self.specs.len(), par(), |i| {
                let (spec, layout) = (&self.specs[i], layouts[i]);
                extract(
                    chunk,
                    spec,
                    false,
                    layout,
                    par_transpose,
                    &shared,
                    part_of[i],
                    self.latest_label[i],
                )
            })?;
        let t_extract = t1.elapsed();
        let latest_label: Vec<Option<ClockValue>> = cols.iter().map(|c| c.latest_label).collect();
        let t2 = std::time::Instant::now();

        // Materialize missing streams, then fan out over (spec x group).
        // `fresh` remembers which, so that a refused chunk can take them
        // away again.
        let mut fresh: Vec<(usize, GroupKey)> = Vec::new();
        // Per spec whose reservations are returned, the new groups held back
        // for the rows before them to decide (`refit_release`).
        let mut held_back: Vec<HashSet<GroupKey>> = vec![HashSet::new(); self.specs.len()];
        // The reservations as they stood, the once-a-bank notice's flags and
        // the notices waiting, for a refused chunk to restore: the groups it
        // created are forgotten, and a notice naming one, or a flag that
        // kept the next chunk's crossing group from being named, outlived
        // them (review round 10, S7-5).
        let refits_before = RefitsBefore {
            reserved: self.refit_reserved.clone(),
            noticed: self.refit_noticed.clone(),
            notices: self.notices.len(),
        };
        // Each group's place in its spec's streams, found once for every use
        // below: a stream is added at the end, so the places of the others
        // stay as they are.
        let mut places: Vec<Vec<usize>> = Vec::with_capacity(self.specs.len());
        // A stream the chunk makes is placed after every one before it.
        let streams_before: Vec<usize> = self.states.iter().map(|hm| hm.len()).collect();
        for (si, spec) in self.specs.iter().enumerate() {
            let mut at_of = Vec::with_capacity(groups[si].len());
            // In the order the group's rows first arrive (`group_indices`).
            for g in 0..groups[si].len() {
                let raw = groups[si].key(g);
                let at = match place_of(&self.states[si], raw) {
                    Some(at) => at,
                    None => {
                        let key = raw.to_key();
                        let gh = crate::stream::draw_group_hash(spec, &key);
                        let mut stream = Stream::new_shared(spec, gh, &self.derived[si].shared)
                            .map_err(|e| polars_err!(ComputeError: "{}", e))?;
                        if stream.refit_reservation() == 0 {
                            refit_release::refit_off_by_default(
                                spec,
                                &mut self.refit_noticed[si],
                                &mut self.notices,
                            );
                        }
                        if spec.closes_at_rows() {
                            // Admitted at its first row, in row order, beside
                            // the closes the chunk makes (`closes.rs`).
                        } else if !self.derived[si].returns_reservations && spec.closes_monotone() {
                            // Its first row closes every other group of the
                            // spec, each giving its reservation back
                            // (`give_back`), so it is admitted against its
                            // own alone, as under a returning spec, whatever
                            // the chunking (task 630's follow-up).
                            let mut alone = 0.0;
                            reserve_refits(
                                spec,
                                &key,
                                &mut stream,
                                &mut alone,
                                &mut self.refit_noticed[si],
                                &mut self.notices,
                            );
                            self.refit_reserved[si] += alone;
                        } else if !self.derived[si].returns_reservations {
                            reserve_refits(
                                spec,
                                &key,
                                &mut stream,
                                &mut self.refit_reserved[si],
                                &mut self.refit_noticed[si],
                                &mut self.notices,
                            );
                        } else if spec.closes_monotone() {
                            if !refit_release::admit_alone(
                                spec,
                                &stream,
                                &mut self.refit_reserved[si],
                            ) {
                                held_back[si].insert(key.clone());
                            }
                        } else if !refit_release::admit_at_once(
                            spec,
                            &stream,
                            &mut self.refit_reserved[si],
                            !held_back[si].is_empty(),
                        ) {
                            held_back[si].insert(key.clone());
                        }
                        let (at, _) = self.states[si].insert_full(key.clone(), stream);
                        fresh.push((si, key));
                        at
                    }
                };
                at_of.push(at);
            }
            places.push(at_of);
        }
        // The chunk's new groups admitted against the bank's total, before
        // any row is learned (review 584, P5-4; `total`).
        if let Some(e) = self.total_refusal(fresh.len()) {
            forget(&mut self.states, &mut self.resolvers, &fresh);
            refits_before.restore(
                &mut self.refit_reserved,
                &mut self.refit_noticed,
                &mut self.notices,
            );
            return Err(e);
        }

        // The rules that close a group at a row of the stream read the chunk
        // in input order across each spec's groups, before any group learns
        // (`closes.rs`): where each group's spans end, the rows they refuse,
        // and the refit admissions in row order. Read only, so a refused
        // chunk moves nothing but the refit bookkeeping `refits_before` puts
        // back.
        let mut plans: Vec<Option<closes::Plan>> = self.specs.iter().map(|_| None).collect();
        let mut plan_refused: Option<(usize, usize, PolarsError)> = None;
        for (si, spec) in self.specs.iter().enumerate() {
            if !spec.closes_at_rows() {
                continue;
            }
            let fresh_of: Vec<bool> = places[si]
                .iter()
                .map(|&at| at >= streams_before[si])
                .collect();
            let sc = &cols[si];
            let planned = closes::plan(
                spec,
                &self.closes[si],
                groups[si],
                &places[si],
                &fresh_of,
                &self.states[si],
                (sc.clock.as_deref(), sc.weight.as_deref()),
                chunk,
                closes::Refits {
                    reserved: self.refit_reserved[si],
                    noticed: &mut self.refit_noticed[si],
                    notices: &mut self.notices,
                },
            );
            match planned {
                Ok(p) => {
                    self.refit_reserved[si] = p.reserved;
                    plans[si] = Some(p);
                }
                Err((row, e)) => {
                    if plan_refused.as_ref().is_none_or(|r| row < r.0) {
                        plan_refused = Some((row, si, e));
                    }
                }
            }
        }

        // One flat task pool over (spec x group), not a loop of per-spec pools.
        // A bank of N single-group specs used to run
        // on one core at a time; now every stream in the bank is one task.
        let specs = &self.specs;
        let derived = &self.derived;
        let cfgs = &self.clock_cfgs;
        // Each task owns a disjoint `&mut Stream`, so the borrow checker needs
        // them pulled out of the maps up front: the chunk's groups' alone,
        // whatever the groups seen. `base` is where the group's run starts in
        // the laid-out columns.
        let mut work: Vec<(usize, &GroupKey, &[usize], usize, &mut Stream)> = Vec::new();
        for (si, hm) in self.states.iter_mut().enumerate() {
            let mut base = 0;
            for (g, (key, stream)) in chunk_streams(hm, &places[si]).enumerate() {
                let idx = groups[si].rows(g);
                if let Some(plan) = &plans[si] {
                    stream.close_bounds =
                        (!plan.bounds[g].is_empty()).then(|| Box::new(plan.bounds[g].clone()));
                    if plan.give_up_new.contains(&g) {
                        stream.refit_give_up();
                    }
                }
                work.push((si, key, idx, base, stream));
                base += idx.len();
            }
        }
        // Longest stream first: with a few big groups and many small ones,
        // starting the big ones last leaves cores idle at the tail.
        work.sort_by_key(|(_, _, idx, _, _)| std::cmp::Reverse(idx.len()));

        // A step back the policy refuses refuses the chunk as a whole: every
        // stream checks its clock schedule on a copy before any model is
        // touched (docs/IMPROVEMENTS.md C3), so the bank is left exactly as it
        // was -- the streams the chunk would have created included, so that
        // `groups()` lists what the bank has learned from -- and the corrected
        // chunk can be fed. A no-op where nothing can refuse: a row-count
        // clock, or `"reset_state"` with a minimum of 0.
        //
        // Where several rows would be refused, the chunk is refused at the
        // first of them in the input, whichever stream, spec or check finds
        // it: that is the row a run cut anywhere before it refuses at, so
        // every chunking names the same row (hard rule 3). The first a
        // stream's checks or the pool's tasks happened to find was a group's
        // longest-first order, or a race, and a cut that left the later row
        // in the next chunk named the earlier one (PLAN 539: the property
        // test drew two groups each stepping back past rows of weight 0).
        // Each check is the row it refuses and its error, the spec's index
        // breaking a tie on one row.
        use cap_prepass::Refused;
        let check = |(si, _, idx, base, stream): &(
            usize,
            &GroupKey,
            &[usize],
            usize,
            &mut Stream,
        )|
         -> Option<Refused> {
            let sc = &cols[*si];
            // A clock that only runs forward is refused by neither check
            // below, and is read once for the two.
            let forward =
                stream.clock_runs_forward(&cfgs[*si], sc.clock.as_deref(), idx.len(), *base);
            // A step that is not a number of clock units, refused by row as
            // a clock value that is not a number is (review 2026-10-06, PB7).
            let steps = if forward {
                None
            } else {
                stream
                    .check_steps(
                        &cfgs[*si],
                        sc.clock.as_deref(),
                        sc.session.as_deref(),
                        sc.weight.as_deref(),
                        idx,
                        *base,
                    )
                    .err()
                    .map(|r| (r.row, *si, non_finite_step(&specs[*si], r, chunk.rows())))
            };
            let clock = if forward {
                None
            } else {
                stream
                    .check_clock(
                        &cfgs[*si],
                        sc.clock.as_deref(),
                        sc.session.as_deref(),
                        sc.weight.as_deref(),
                        idx,
                        *base,
                    )
                    .err()
                    .map(|r| (r.row, *si, backwards_clock(&specs[*si], r, chunk.rows())))
            };
            // Under `label_clock`, a label time before its row, or a buffer
            // past its bound (task 341). Asked only of a spec with one: the
            // call is ten arguments a group (task 375, P32). Asked of the
            // rows before a refused step alone: its schedule stops at one,
            // and a label refused before it is the first.
            let before = [&steps, &clock]
                .into_iter()
                .flatten()
                .map(|r| r.0)
                .min()
                .map_or(idx.len(), |row| idx.partition_point(|&i| i < row));
            let idx = &idx[..before];
            let labels = specs[*si]
                .label_clock
                .is_some()
                .then(|| {
                    stream.check_labels(
                        &specs[*si],
                        &cfgs[*si],
                        &sc.features,
                        sc.clock.as_deref(),
                        sc.label.as_ref(),
                        sc.session.as_deref(),
                        sc.weight.as_deref(),
                        idx,
                        *base,
                    )
                })
                .and_then(Result::err)
                .map(|r| {
                    let message = r.message(&specs[*si], chunk.rows());
                    (r.row(), *si, polars_err!(ComputeError: "{}", message))
                });
            // In this order on one row: a step that is not a number is what
            // the clock check would misread.
            [steps, clock, labels]
                .into_iter()
                .flatten()
                .min_by_key(|r| (r.0, r.1))
        };
        let first = |a: Refused, b: Refused| if (b.0, b.1) < (a.0, a.1) { b } else { a };
        let checked = if par() {
            work.par_iter().filter_map(check).reduce_with(first)
        } else {
            work.iter().filter_map(check).reduce(first)
        };
        let checked = match (checked, plan_refused) {
            (Some(a), Some(b)) => Some(first(a, b)),
            (a, b) => a.or(b),
        };
        let checked = match checked {
            Some((_, _, e)) => Err(e),
            None => Ok(()),
        };
        if let Err(e) = checked {
            drop(work);
            forget(&mut self.states, &mut self.resolvers, &fresh);
            refits_before.restore(
                &mut self.refit_reserved,
                &mut self.refit_noticed,
                &mut self.notices,
            );
            return Err(e);
        }

        // ---- the formula targets (docs/PLAN.md task 104) ----
        // Each spec's window core takes the chunk's rows in chunk order,
        // after the clock check and before anything learns, and says which
        // held rows it resolved and at which row. What can refuse before a
        // row goes in -- a column the chunk has not got, a core that cannot
        // be built or resumed -- is done for every spec first; what can
        // refuse after -- a formula whose strict cast fails on the resolved
        // rows, the window pre-pass, a `glm`'s target outside its support --
        // is covered by a snapshot of the cores, taken only where such a
        // refusal is possible: a formula with a cast, a second spec with
        // formula targets (its own early refusals come after the first was
        // fed), a `glm`, or a ring that could refuse (R1 D5, R2 F1). The clock check has run, so the cores refuse no row.
        let mut formulas: Vec<Option<FormulaBundle>> = specs.iter().map(|_| None).collect();
        let formula_specs: Vec<usize> = (0..specs.len())
            .filter(|&si| specs[si].targets.any_formula())
            .collect();
        // The resolvers take their groups as key and rows pairs: built for
        // the specs with formula targets alone.
        let formula_groups: Vec<Vec<(GroupKey, Vec<usize>)>> = (0..specs.len())
            .map(|si| {
                if specs[si].targets.any_formula() {
                    groups[si].pairs()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let mut frames: Vec<Option<crate::resolvers::Prepared>> =
            specs.iter().map(|_| None).collect();
        for &si in &formula_specs {
            match prepare_targets(
                &specs[si],
                &mut self.resolvers[si],
                chunk,
                &formula_groups[si],
                self.rows_fed,
            ) {
                Ok(f) => frames[si] = Some(f),
                Err(e) => {
                    drop(work);
                    forget(&mut self.states, &mut self.resolvers, &fresh);
                    refits_before.restore(
                        &mut self.refit_reserved,
                        &mut self.refit_noticed,
                        &mut self.notices,
                    );
                    return Err(e);
                }
            }
        }
        let needs_snapshot = !formula_specs.is_empty()
            && (formula_specs.len() > 1
                // A `glm`'s resolved targets are held to its family's
                // support (review 2026-11-23, GLM-6).
                || formula_specs.iter().any(|&si| {
                    matches!(specs[si].model, ModelKind::Glm { .. })
                        || specs[si].kalman_is_non_gaussian()
                })
                || formula_specs.iter().any(|&si| {
                    specs[si]
                        .targets
                        .defs()
                        .iter()
                        .any(|t| t.formula.as_ref().is_some_and(|f| f.contains_call("cast")))
                })
                || (self.window_prepass
                    && work.iter().any(|(si, _, idx, _, stream)| {
                        specs[*si].model.keeps_window_ring()
                            && stream.could_refuse_window(idx.len())
                    }))
                || (self.window_prepass
                    && work.iter().any(|(si, _, idx, _, stream)| {
                        cap_prepass::at_risk(&specs[*si], stream, idx.len())
                    })));
        // Only the cores of the chunk's groups are fed, so only those are kept.
        let snapshot: Vec<(usize, Vec<(GroupKey, WindowsRun)>)> = if needs_snapshot {
            formula_specs
                .iter()
                .map(|&si| (si, self.resolvers[si].snapshot(&formula_groups[si])))
                .collect()
        } else {
            Vec::new()
        };
        // From here the formula cores move. A call that stops before it
        // returns -- a panic -- leaves the bank broken; a refusal that puts
        // the cores back clears it. Without a snapshot nothing can put them
        // back, so a refusal from here leaves it broken too (`torn`).
        let torn = !formula_specs.is_empty() && !needs_snapshot;
        if !formula_specs.is_empty() {
            self.broken = Some(STOPPED_LEARNING.into());
        }
        #[cfg(test)]
        if std::mem::take(&mut self.panic_as_cores_move) {
            panic!("bank: a panic as the cores move, which a test asked for");
        }
        let mut resolved: Result<(), PolarsError> = Ok(());
        for &si in &formula_specs {
            match resolve_targets(
                &specs[si],
                &mut self.resolvers[si],
                frames[si].as_ref().expect("prepared above"),
                &formula_groups[si],
                layouts[si],
                self.rows_fed,
            ) {
                Ok(b) => formulas[si] = Some(b),
                Err(e) => {
                    resolved = Err(e);
                    break;
                }
            }
        }
        if let Err(e) = resolved {
            drop(work);
            for (si, cores) in snapshot {
                self.resolvers[si].restore(cores);
            }
            forget(&mut self.states, &mut self.resolvers, &fresh);
            refits_before.restore(
                &mut self.refit_reserved,
                &mut self.refit_noticed,
                &mut self.notices,
            );
            self.broken = torn.then(|| e.to_string());
            return Err(e);
        }

        // A ring the chunk would take past a refusing `window_budget` refuses
        // it whole as well: every stream replays its schedule on shadows of
        // its rings before any stream runs (docs/PLAN.md task 115 (d)), so
        // the bank is left as it was, where it used to find the overrun with
        // the chunk half learned and refuse every call after. A session close
        // starts a fresh stream within the chunk, as `process` does.
        // Only a spec that keeps a ring has one to replay: for any other the
        // pass was a vector and a session scan a task (task 270, G-1).
        // Where only the rows can tell whether a snapshot grows past the
        // budget, the group's copy is run below, with those near a state cap
        // (`Prepass::Unsure`).
        let mut unsure = vec![false; work.len()];
        let mut over = None;
        if self.window_prepass && specs.iter().any(|s| s.model.keeps_window_ring()) {
            let replay = |(wi, (si, key, idx, base, stream)): (
                usize,
                &(usize, &GroupKey, &[usize], usize, &mut Stream),
            )| {
                let (spec, sc) = (&specs[*si], &cols[*si]);
                let bounds = segments(
                    stream,
                    spec,
                    sc.session.as_deref(),
                    sc.weight.as_deref(),
                    idx,
                    *base,
                );
                let mut starts = vec![0];
                starts.extend(self::starts(&bounds, idx.len()));
                let mut spare: Option<Stream> = None;
                for (seg, &start) in starts.iter().enumerate() {
                    let end = starts.get(seg + 1).copied().unwrap_or(idx.len());
                    let s: &Stream = if seg == 0 {
                        stream
                    } else {
                        spare.insert(
                            Stream::new_for(spec, crate::stream::draw_group_hash(spec, key))
                                .ok()?,
                        )
                    };
                    let run = &idx[start..end];
                    match s.window_prepass(
                        spec,
                        &cfgs[*si],
                        &sc.features,
                        &sc.targets,
                        sc.clock.as_deref(),
                        sc.label.as_ref(),
                        sc.session.as_deref(),
                        sc.weight.as_deref(),
                        run,
                        *base + start,
                        formulas[*si].as_ref().map(|b| b.targets(key)),
                    ) {
                        Prepass::Fits => {}
                        Prepass::Over(bytes, cadence, row) => {
                            let e = over_budget(spec, key, bytes, cadence, Some(row));
                            return Some(Err((row, *si, e)));
                        }
                        Prepass::Unsure => return Some(Ok(wi)),
                    }
                }
                None
            };
            let keeps =
                |(_, (si, ..)): &(usize, &(usize, &GroupKey, &[usize], usize, &mut Stream))| {
                    specs[*si].model.keeps_window_ring()
                };
            // The first row in the input any group's ring would pass its
            // budget at, the spec's index breaking a tie: every chunking
            // names the same row, as the clock's checks above do (review
            // 2026-12-05, IMP-19 (2); PLAN 539).
            let found: Vec<Result<usize, Refused>> = if par() {
                work.par_iter()
                    .enumerate()
                    .filter(keeps)
                    .filter_map(replay)
                    .collect()
            } else {
                work.iter()
                    .enumerate()
                    .filter(keeps)
                    .filter_map(replay)
                    .collect()
            };
            for f in found {
                match f {
                    Ok(wi) => unsure[wi] = true,
                    Err(e) => {
                        over = Some(match over {
                            Some(o) => first(o, e),
                            None => e,
                        });
                    }
                }
            }
        }

        // A state the data sizes that the chunk's rows would take past its
        // cap refuses the chunk whole too, the bank left as it was (review
        // 584, P5-1; `cap_prepass`).
        let checked = if self.window_prepass {
            cap_prepass::refusal(
                &work,
                (&unsure, over),
                specs,
                derived,
                &self.layers,
                &layouts,
                n,
                cfgs,
                &mut cols,
                &formulas,
                chunk.rows(),
                clock_dtypes,
            )
        } else {
            Ok(vec![false; work.len()])
        };
        let checked = match checked {
            Ok(c) => c,
            Err(e) => {
                drop(work);
                for (si, cores) in snapshot {
                    self.resolvers[si].restore(cores);
                }
                forget(&mut self.states, &mut self.resolvers, &fresh);
                refits_before.restore(
                    &mut self.refit_reserved,
                    &mut self.refit_noticed,
                    &mut self.notices,
                );
                self.broken = torn.then(|| e.to_string());
                return Err(e);
            }
        };

        // How each group's run follows its counter (task 611): where the
        // pre-pass ran its copy over the chunk first and it passed, the run
        // need only say the notice; where none did (no pre-pass, or a reader
        // whose inputs the replay could not make), its instances go a plan
        // at a time together near the line.
        for ((_, _, _, _, stream), &c) in work.iter_mut().zip(&checked) {
            stream.counter_run = if c {
                crate::stream::CounterRun::Checked
            } else {
                crate::stream::CounterRun::Guard
            };
        }

        // Multi-layer topological execution covering both `prior_from`
        // parent-child chains and `seqtest` comparisons. Specs in the same
        // layer have no dependencies on one another and run in parallel on the
        // bank's pool; layers run in topological order so every parent spec
        // captures its pre/post coefficients (and every compared spec
        // assembles its residuals) before downstream layers consume them.
        let mut layer_of = vec![0usize; specs.len()];
        for (li, layer) in self.layers.iter().enumerate() {
            for &si in layer {
                layer_of[si] = li;
            }
        }
        let mut layer_work: Vec<Vec<_>> = (0..self.layers.len()).map(|_| Vec::new()).collect();
        for item in work {
            layer_work[layer_of[item.0]].push(item);
        }
        let mut out: Vec<Option<StructArray>> = specs.iter().map(|_| None).collect();
        let mut per_spec_rows: Vec<Vec<Box<ChunkOut>>> =
            (0..specs.len()).map(|_| Vec::new()).collect();
        let mut closed: Vec<ClosedRow> = Vec::new();
        let mut parent_priors: Vec<Option<Arc<PriorRows>>> =
            (0..specs.len()).map(|_| None).collect();
        // From here the streams learn, and raise their notices as they do:
        // a return before the end leaves them in the streams
        // (`notices_left`).
        let notices_left = std::mem::replace(&mut self.notices_left, true);
        // And the bank is broken until the call completes: a panic in a
        // worker, or an error after a layer learned, leaves streams that
        // hold rows whose output was never returned.
        self.broken = Some(STOPPED_LEARNING.into());
        let mut t_process = std::time::Duration::ZERO;
        let mut t_assemble = std::time::Duration::ZERO;

        for (li, layer_specs) in self.layers.iter().enumerate() {
            let t_layer = std::time::Instant::now();
            for &si in layer_specs {
                if let Some(ab) = derived[si].compare {
                    cols[si].targets = compare_targets(&specs[si], ab, &out, layouts[si])
                        .inspect_err(|e| self.broken = Some(e.to_string()))?;
                }
                // The parent's priors as they are, read by each child through
                // its runs' rows (`PriorRows::view`), not copied a child.
                if let Some(pi) = derived[si].prior_parent {
                    let parent = parent_priors[pi]
                        .clone()
                        .expect("parent spec ran in an earlier topological layer");
                    cols[si].prior = Some(parent);
                }
            }
            let w_layer = std::mem::take(&mut layer_work[li]);
            let mut layer_caps: Vec<Vec<ParentCapture>> =
                (0..specs.len()).map(|_| Vec::new()).collect();
            if !w_layer.is_empty() {
                let mut sinks_l =
                    sinks(w_layer.iter().map(|w| w.0), specs, derived, n, clock_dtypes);
                // The groups held back for the rows before them run in later
                // waves, once those rows have said which refits finished
                // (`refit_release`); every other group runs in the first.
                let (first, mut deferral) = refit_release::Deferral::split(
                    w_layer,
                    |si| derived[si].returns_reservations,
                    |si, key| held_back[si].contains(key),
                );
                let mut wave = Some(first).filter(|w| !w.is_empty());
                let mut filled_l = Vec::new();
                loop {
                    let Some(w) = wave.take() else {
                        match deferral.next_wave(
                            specs,
                            &mut self.refit_reserved,
                            &mut self.refit_noticed,
                            &mut self.notices,
                        ) {
                            Some(next) => {
                                wave = Some(next);
                                continue;
                            }
                            None => break,
                        }
                    };
                    let (rows_l, closed_l, filled_w, left_l, caps_l, released_l) = process(
                        w,
                        specs,
                        derived,
                        cfgs,
                        &cols,
                        &formulas,
                        chunk.rows(),
                        &mut sinks_l,
                        &mut self.spares,
                    );
                    deferral.observe(released_l);
                    filled_l.extend(filled_w);
                    closed.extend(closed_l);
                    for o in left_l {
                        self.spares.give(o);
                    }
                    for (si, cap) in caps_l {
                        layer_caps[si].push(cap);
                    }
                    for (si, r) in rows_l.into_iter().flatten() {
                        match r {
                            Ok(o) => per_spec_rows[si].push(o),
                            Err(e) => {
                                drop(deferral);
                                drop(layer_work);
                                forget(&mut self.states, &mut self.resolvers, &fresh);
                                refits_before.restore(
                                    &mut self.refit_reserved,
                                    &mut self.refit_noticed,
                                    &mut self.notices,
                                );
                                self.broken = Some(e.to_string());
                                return Err(e);
                            }
                        }
                    }
                }
                // The reservations returned in the layer, whatever row.
                for r in deferral.released() {
                    self.refit_reserved[r.si] -= r.bytes;
                }
                drop(deferral);
                #[cfg(test)]
                if li == 0 && std::mem::take(&mut self.panic_while_learning) {
                    panic!("bank: a panic after learning, which a test asked for");
                }
                if li == 0 && std::mem::take(&mut self.fail_after_learning) {
                    drop(layer_work);
                    // The hook alone leaves the bank unbroken: its tests save
                    // what such a call leaves.
                    self.broken = None;
                    return Err(polars_err!(ComputeError:
                        "bank: a failure after learning, which a test asked for. Turn off \
                         fail_next_call_after_learning to learn without it."
                    ));
                }
                t_process += t_layer.elapsed();
                let t_asm = std::time::Instant::now();
                finish_sinks(filled_l, &mut out)
                    .inspect_err(|e| self.broken = Some(e.to_string()))?;
                t_assemble += t_asm.elapsed();
            } else {
                t_process += t_layer.elapsed();
            }
            // Scatter parent captures into chunk-order buffers before downstream
            // layers run (even on 0-row chunks so downstream always finds Some).
            for &si in layer_specs {
                if derived[si].is_prior_parent {
                    let width =
                        specs[si].m() * (specs[si].k() + usize::from(specs[si].fit_intercept));
                    parent_priors[si] = Some(Arc::new(prior::scatter_parent_captures(
                        &layer_caps[si],
                        n,
                        width,
                    )));
                }
            }
            let t_asm = std::time::Instant::now();
            assemble_phase(
                specs,
                derived,
                n,
                &mut per_spec_rows,
                &mut out,
                clock_dtypes,
                |si| layer_of[si] == li,
                &mut self.spares,
            )
            .inspect_err(|e| self.broken = Some(e.to_string()))?;
            t_assemble += t_asm.elapsed();
        }
        // Every layer learned and assembled: what is left cannot fail.
        self.broken = None;
        let _ = t2;
        // The readiness notices the chunk raised (docs/WARMUP-AND-CONVERGENCE.md
        // §3), each once per (spec, group, instance), named by both, for
        // the caller to surface as it sees fit -- a warning in Python, a
        // line on stderr from the runner. A stream raises them only as it
        // learns, and every call that completes takes them, so only the
        // chunk's groups can hold any (task 332), taken by spec and then in
        // the order their rows first arrive. Taken before the monotone close
        // below removes the groups it finishes: taken after it, a notice
        // raised in the call that closed its group was lost, and said only
        // where a chunk ended between the group and the next (task 333).
        // After a call that learned and returned early, every stream's; and
        // on the first call a loaded bank completes, since a file's streams
        // keep what such a call left them (task 340).
        for (si, hm) in self.states.iter_mut().enumerate() {
            let spec = &self.specs[si];
            let mut skipped_rows = 0u64;
            let mut skipped_groups = 0u64;
            if notices_left {
                for (key, stream) in hm.iter_mut() {
                    say_notices(&mut self.notices, spec, key, stream);
                    let n = stream.take_skipped_step_back();
                    if n > 0 {
                        skipped_rows = skipped_rows.saturating_add(n);
                        if !self.defer_step_back || stream.mark_skipped_in_run() {
                            skipped_groups += 1;
                        }
                    }
                }
            } else {
                for &at in &places[si] {
                    if let Some((key, stream)) = hm.get_index_mut(at) {
                        say_notices(&mut self.notices, spec, key, stream);
                        let n = stream.take_skipped_step_back();
                        if n > 0 {
                            skipped_rows = skipped_rows.saturating_add(n);
                            if !self.defer_step_back || stream.mark_skipped_in_run() {
                                skipped_groups += 1;
                            }
                        }
                    }
                }
            }
            if skipped_rows > 0 {
                if self.defer_step_back {
                    if self.step_back_run.len() < self.specs.len() {
                        self.step_back_run.resize(self.specs.len(), (0, 0));
                    }
                    let (r, g) = &mut self.step_back_run[si];
                    *r = r.saturating_add(skipped_rows);
                    *g = g.saturating_add(skipped_groups);
                } else {
                    self.notices
                        .push(step_back_notice(spec, skipped_rows, skipped_groups));
                }
            }
        }
        self.notices_left = false;
        // The groups the chunk touched, read for the bank's total before a
        // monotone close moves any.
        self.note_total(&places);
        // ---- the monotone close batch (E54) ----
        // After both phases and in key order: every group below the chunk's
        // largest key is finished, whatever the chunking, because every row
        // of it precedes the first row of a greater key.
        for si in 0..self.specs.len() {
            if !self.specs[si].closes_monotone() {
                continue;
            }
            if groups[si].is_empty() {
                continue;
            }
            let integer = integer_keys[si];
            let starts: Vec<(GroupKey, usize)> = groups[si]
                .iter()
                .map(|(k, idx)| (k.to_key(), idx[0]))
                .collect();
            let max_key = starts.last().expect("the chunk has a group").0.clone();
            let mut closing: Vec<GroupKey> = self.states[si]
                .keys()
                .filter(|k| key_cmp(k, &max_key, integer) == std::cmp::Ordering::Less)
                .cloned()
                .collect();
            closing.sort_by(|a, b| key_cmp(a, b, integer));
            for key in closing {
                // The closing row is the first row of the first greater key
                // in this chunk; a group closed without a row of its own here
                // closes at the chunk's first row.
                let at = starts.partition_point(|(k, _)| {
                    key_cmp(k, &key, integer) != std::cmp::Ordering::Greater
                });
                let at = starts.get(at).map_or(0, |(_, r)| *r);
                let stream = self.states[si]
                    .swap_remove(&key)
                    .expect("key came from the map");
                self.total.held[si] = self.total.held[si].saturating_sub(stream.held_noted);
                // The reservation of a refit still waiting comes back at
                // the close, as the next group's admission took it
                // (`refit_release::admit_alone`); under a spec that keeps
                // them, the group's reservation, as a drop's.
                give_back(
                    &self.specs[si],
                    self.derived[si].returns_reservations,
                    &mut self.refit_reserved[si],
                    &stream,
                    crate::stream::draw_group_hash(&self.specs[si], &key),
                );
                closed.extend(close_rows(si, &self.specs[si], &key, &stream, at));
            }
            self.high_water[si] = Some(max_key);
        }
        // ---- the closes at rows (`closes.rs`) ----
        // Each group that ends the chunk closed, its row already made where
        // it closed, and each saved group closed without a row here, is
        // freed: its reservation went back at its close, as the plan read it.
        for (si, plan) in plans.iter().enumerate() {
            let Some(plan) = plan else { continue };
            for (g, key) in plan.keys.iter().enumerate() {
                if plan.ends_closed[g] {
                    self.free_closed(si, key);
                }
            }
            for (key, at, _) in &plan.outside {
                if let Some(stream) = self.states[si].get(key) {
                    closed.extend(close_rows(si, &self.specs[si], key, stream, *at));
                }
                self.free_closed(si, key);
            }
            closes::commit(&mut self.closes[si], plan);
        }
        self.queue_closed(closed, &integer_keys);

        if timing {
            let total = t0.elapsed();
            eprintln!(
                "RHEON_TIMING rows={n} extract={:.1}ms group={:.1}ms process={:.1}ms \
                 assemble={:.1}ms total={:.1}ms ({:.0} rows/s)",
                t_extract.as_secs_f64() * 1e3,
                t_group.as_secs_f64() * 1e3,
                t_process.as_secs_f64() * 1e3,
                t_assemble.as_secs_f64() * 1e3,
                total.as_secs_f64() * 1e3,
                n as f64 / total.as_secs_f64()
            );
        }
        // Saturating: a count a state file carries at the top of its range
        // wrapped to the chunk's size in a release build (task 160, PA2).
        self.rows_fed = self.rows_fed.saturating_add(n as u64);
        self.latest_label = latest_label;
        Ok(out
            .into_iter()
            .map(|c| c.expect("every spec is assembled in one of the two phases"))
            .collect())
    }

    /// Score one chunk against the bank as it stands, learning nothing
    /// (docs/ENHANCEMENTS.md E31): for every row, the struct
    /// [`Self::fit_predict`] would produce for it as the next row of its
    /// group's stream. The bank is not touched -- not the models, the clocks,
    /// the diagnostics or the row counts -- so the call is `&self` and any
    /// number of them can run at once, and row order does not matter.
    /// Under an `embargo` it releases nothing: a held row whose delay has
    /// passed by a scored row's clock stays held, for the next
    /// [`Self::fit_predict`] to learn, so every row is scored against the
    /// models as the last one left them (review round 4, PB3).
    ///
    /// The frame needs each spec's feature and clock columns. A target
    /// column is optional and yields `resid` where present; the session
    /// column is optional and feeds `session_gap`; a weight column is not
    /// read. Rows of a group the bank has never seen are null throughout,
    /// like a skipped row. Per field, see [`Stream::predict_chunk`].
    ///
    /// # Errors
    ///
    /// As [`Self::fit_predict`]'s, less a missing target, which is not one.
    pub fn predict(&self, df: &DataFrame) -> PolarsResult<Vec<Column>> {
        self.predict_from(df, 0)
    }

    /// [`Self::predict`] for rows `row_base..` of a longer input, as
    /// [`Self::fit_predict_from`] is to [`Self::fit_predict`].
    pub fn predict_from(&self, df: &DataFrame, row_base: usize) -> PolarsResult<Vec<Column>> {
        self.predict_rows(df, crate::arrow::InputRows::from_base(row_base))
    }

    /// [`Self::predict_from`] for the input rows `rows` names, as
    /// [`Self::fit_predict_rows`] takes them.
    pub fn predict_rows(
        &self,
        df: &DataFrame,
        rows: crate::arrow::InputRows,
    ) -> PolarsResult<Vec<Column>> {
        self.refuse_if_broken()?;
        let chunk = crate::arrow::chunk_from_frame_rows(df, &self.specs, rows)?;
        let arrays = self.predict_arrow(&chunk)?;
        named_columns(&self.specs, arrays)
    }

    /// [`Self::predict`] over Arrow, as [`Self::fit_predict_arrow`] is to
    /// [`Self::fit_predict`].
    pub fn predict_arrow(&self, chunk: &ArrowChunk) -> PolarsResult<Vec<StructArray>> {
        self.refuse_if_broken()?;
        self.threads.pool()?;
        if self.runs_inline(chunk.height()) {
            let _inline = crate::pool::Inline::enter();
            self.predict_on_pool(chunk)
        } else {
            self.threads.install(|| self.predict_on_pool(chunk))
        }
    }

    pub(super) fn predict_on_pool(&self, chunk: &ArrowChunk) -> PolarsResult<Vec<StructArray>> {
        // Scoring changes nothing, so a type the bank has not seen is read
        // off the chunk and not kept (task 152); another number type than
        // the bank's is refused, as in a learning run (task 200).
        let (clock_dtypes, _) = self.clock_forms(chunk)?;
        let n = chunk.height();
        self.refuse_if_broken()?;
        self.refuse_name_clash(chunk.names())?;
        // A key column of another form names no group the bank holds, and
        // would score every row as a stream never seen (N22).
        self.key_forms(chunk)?;
        let (partitions, part_of) = groups::shared_group_indices(chunk, &self.specs)?;
        let groups: Vec<&Groups<'_>> = part_of.iter().map(|&u| &partitions[u]).collect();
        let layouts: Vec<Option<&[usize]>> = groups.iter().map(|g| g.layout()).collect();
        let par_transpose = transposes_in_parallel(&self.specs);
        let shared = SharedCols::of(chunk, &self.specs, &part_of, &layouts, true)?;
        let mut cols: Vec<SpecColumns> =
            map_range_maybe_par::<_, PolarsResult<_>>(self.specs.len(), par(), |i| {
                let (spec, layout) = (&self.specs[i], layouts[i]);
                extract(
                    chunk,
                    spec,
                    true,
                    layout,
                    par_transpose,
                    &shared,
                    part_of[i],
                    None,
                )
            })?;

        let specs = &self.specs;
        let derived = &self.derived;
        let cfgs = &self.clock_cfgs;
        let mut layer_of = vec![0usize; specs.len()];
        for (li, layer) in self.layers.iter().enumerate() {
            for &si in layer {
                layer_of[si] = li;
            }
        }
        let mut out: Vec<Option<StructArray>> = specs.iter().map(|_| None).collect();
        let mut per_spec_rows: Vec<Vec<Box<ChunkOut>>> =
            (0..specs.len()).map(|_| Vec::new()).collect();
        let mut parent_live_pre: Vec<Option<Arc<PriorRows>>> =
            (0..specs.len()).map(|_| None).collect();
        // Scoring keeps no run buffers between calls: these go when it ends.
        let mut spares = Spares::default();

        for (li, layer_specs) in self.layers.iter().enumerate() {
            for &si in layer_specs {
                if let Some(ab) = derived[si].compare {
                    cols[si].targets = compare_targets(&specs[si], ab, &out, layouts[si])?;
                }
                if let Some(pi) = derived[si].prior_parent {
                    let parent = parent_live_pre[pi]
                        .clone()
                        .expect("parent spec scored in an earlier topological layer");
                    cols[si].prior = Some(parent);
                }
            }
            let mut work_l: Vec<(usize, &[usize], usize, ScoreStream<'_>)> = Vec::new();
            for &si in layer_specs {
                let hm = &self.states[si];
                let mut base = 0;
                for (key, idx) in groups[si].iter() {
                    if let Some(at) = place_of(hm, key) {
                        work_l.push((si, idx, base, ScoreStream::Live(&hm[at])));
                    } else if derived[si].prior_parent.is_some() {
                        // Unseen cold-start child group borrows live parent
                        // coefficients without mutating bank state.
                        let owned = key.to_key();
                        let fresh = Stream::new_for(
                            &specs[si],
                            crate::stream::draw_group_hash(&specs[si], &owned),
                        )
                        .map_err(|e| polars_err!(ComputeError: "{}", e))?;
                        work_l.push((si, idx, base, ScoreStream::Fresh(Box::new(fresh))));
                    }
                    base += idx.len();
                }
            }
            work_l.sort_by_key(|(_, idx, _, _)| std::cmp::Reverse(idx.len()));
            if !work_l.is_empty() {
                for (si, r) in score(work_l, specs, cfgs, &cols) {
                    per_spec_rows[si].push(r?);
                }
            }
            assemble_phase(
                specs,
                derived,
                n,
                &mut per_spec_rows,
                &mut out,
                &clock_dtypes,
                |si| layer_of[si] == li,
                &mut spares,
            )?;
            for &si in layer_specs {
                if derived[si].is_prior_parent {
                    parent_live_pre[si] = Some(Arc::new(prior::collect_live_parent_prior(
                        &specs[si],
                        &self.states[si],
                        groups[si],
                        cols[si].prior.as_deref(),
                        n,
                    )));
                }
            }
        }
        Ok(out
            .into_iter()
            .map(|c| c.expect("every spec is assembled in one of the topological layers"))
            .collect())
    }
}
