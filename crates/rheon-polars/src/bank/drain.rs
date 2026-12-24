//! Advance the bank's clock to a time without feeding a new row, releasing and
//! learning every held row whose wait (`embargo` or `label_clock`) has matured
//! (`Bank::drain_to`).

use std::collections::{HashMap, HashSet};

use super::*;
use crate::stream::{ClockDtype, IntWidth, write_ready_coefs};
use refusals::{over_budget, over_state_cap_before};

/// Check that `v` fits inside an integer clock column's recorded width.
fn check_int_width(who: &str, spec: &Spec, width: IntWidth, v: i64) -> PolarsResult<()> {
    let fits = match width {
        IntWidth::I8 => i8::try_from(v).is_ok(),
        IntWidth::I16 => i16::try_from(v).is_ok(),
        IntWidth::I32 => i32::try_from(v).is_ok(),
        IntWidth::I64 => true,
        IntWidth::U8 => u8::try_from(v).is_ok(),
        IntWidth::U16 => u16::try_from(v).is_ok(),
        IntWidth::U32 => u32::try_from(v).is_ok(),
        IntWidth::U64 => v >= 0,
    };
    if !fits {
        let name = match width {
            IntWidth::I8 => "Int8",
            IntWidth::I16 => "Int16",
            IntWidth::I32 => "Int32",
            IntWidth::I64 => "Int64",
            IntWidth::U8 => "UInt8",
            IntWidth::U16 => "UInt16",
            IntWidth::U32 => "UInt32",
            IntWidth::U64 => "UInt64",
        };
        polars_bail!(ComputeError:
            "spec {:?}: {who} clock {v} is outside the range of the clock column's dtype \
             {name}. Pass an integer clock value within {name}.",
            spec.name
        );
    }
    Ok(())
}

/// Validate that `clock` matches `spec`'s clock dtype (or its declared spans
/// when the spec has not yet seen any chunk). `who` names the call in a
/// refusal: `drain_to`, `drop_groups(before=)` or a read `at=`. Only a call
/// that `moves` the clock there holds an integer value to the column's
/// width: a comparison needs no bound, and a cut-off below an unsigned
/// clock's 0 drops nothing.
pub(super) fn check_clock_dtype(
    who: &str,
    spec: &Spec,
    dtype: Option<&ClockDtype>,
    clock: ClockValue,
    moves: bool,
) -> PolarsResult<()> {
    if spec.clock.is_none() {
        return match clock {
            ClockValue::I64(_) | ClockValue::F64(_) => Ok(()),
            ClockValue::Ns(_) => Err(crate::wrong_type(format!(
                "spec {:?}: {who} received a temporal clock, but this spec has no clock \
                 column (row-count clock). Pass an integer row index instead.",
                spec.name
            ))),
        };
    }
    let col = spec.clock.as_deref().unwrap_or("");
    match dtype {
        Some(ClockDtype::Numeric) => match clock {
            ClockValue::F64(_) => Ok(()),
            ClockValue::I64(_) => Err(crate::wrong_type(format!(
                "spec {:?}: clock column {col:?} is floating-point, but {who} received an \
                 integer clock. Pass a floating-point clock value.",
                spec.name
            ))),
            ClockValue::Ns(_) => Err(crate::wrong_type(format!(
                "spec {:?}: clock column {col:?} is numeric, but {who} received a temporal \
                 clock. Pass a numeric clock value.",
                spec.name
            ))),
        },
        Some(ClockDtype::Int(w)) => match clock {
            ClockValue::I64(v) if moves => check_int_width(who, spec, *w, v),
            ClockValue::I64(_) => Ok(()),
            ClockValue::F64(_) => Err(crate::wrong_type(format!(
                "spec {:?}: clock column {col:?} is an integer clock, but {who} received a \
                 floating-point clock. Pass an integer clock value.",
                spec.name
            ))),
            ClockValue::Ns(_) => Err(crate::wrong_type(format!(
                "spec {:?}: clock column {col:?} is an integer clock, but {who} received a \
                 temporal clock. Pass an integer clock value.",
                spec.name
            ))),
        },
        Some(ClockDtype::Date | ClockDtype::Datetime { .. } | ClockDtype::Duration { .. }) => {
            match clock {
                ClockValue::Ns(_) => Ok(()),
                ClockValue::F64(_) | ClockValue::I64(_) => Err(crate::wrong_type(format!(
                    "spec {:?}: clock column {col:?} is temporal, but {who} received a numeric \
                     clock. Pass a temporal clock value matching the clock column.",
                    spec.name
                ))),
            }
        }
        Some(ClockDtype::Rows) => Ok(()),
        None => {
            // No chunk seen yet: check against declared duration spans.
            let has_duration = spec
                .clock_spans()
                .iter()
                .any(|(_, span)| span.is_duration());
            if has_duration && !matches!(clock, ClockValue::Ns(_)) {
                return Err(crate::wrong_type(format!(
                    "spec {:?}: clock column {col:?} uses duration parameters, so it requires a \
                     temporal clock, but {who} received a numeric clock. Pass a temporal clock \
                     value.",
                    spec.name
                )));
            }
            Ok(())
        }
    }
}

/// Read the current ready coefficients of `parent_si` (recursing across
/// transitive `prior_from` parents if needed) for a child spec's group `key`.
fn read_parent_post(
    specs: &[Spec],
    derived: &[SpecDerived],
    states: &[Streams],
    overrides: Option<&HashMap<(usize, GroupKey), Stream>>,
    child_si: usize,
    child_key: &GroupKey,
) -> Option<Vec<f64>> {
    let pi = derived[child_si].prior_parent?;
    let parent_spec = &specs[pi];
    let child_spec = &specs[child_si];
    let parent_key = if parent_spec.group.is_none() {
        GroupKey::ungrouped()
    } else if parent_spec.group == child_spec.group {
        child_key.clone()
    } else {
        // Parent is grouped on a different column than the child; without a
        // row we cannot map a child group to a unique parent group.
        return None;
    };

    let upstream = if derived[pi].prior_parent.is_some() {
        read_parent_post(specs, derived, states, overrides, pi, &parent_key)
    } else {
        None
    };

    let m = parent_spec.m();
    let k_total = parent_spec.k() + usize::from(parent_spec.fit_intercept);
    let width = m * k_total;
    let stream_ref: Option<&Stream> = overrides
        .and_then(|ov| ov.get(&(pi, parent_key.clone())))
        .or_else(|| states[pi].get(&parent_key));

    if let Some(stream) = stream_ref {
        if let Some((_, model)) = stream.first_model() {
            let settled = stream.first_settled();
            let mut tn = Vec::new();
            let mut buf = vec![f64::NAN; width];
            write_ready_coefs(
                model,
                m,
                k_total,
                stream.min_weight_floors(),
                parent_spec.min_settled_frac_or_default(),
                settled,
                parent_spec.max_error_inflation_or_default(),
                upstream.as_deref(),
                &mut tn,
                &mut buf,
            );
            return Some(buf);
        }
    } else if let Some(up) = upstream
        && parent_spec.model.has_dynamic_prior()
        && parent_spec.min_periods_or_default() == 0.0
    {
        return Some(up);
    }
    None
}

impl Bank {
    /// Per spec, the clock column's dtype as first seen (or `None` before the
    /// first chunk).
    pub fn clock_dtypes(&self) -> &[Option<ClockDtype>] {
        &self.clock_dtypes
    }

    /// Advance every stream's clock to `clock` without feeding a new row,
    /// releasing and learning every held row whose wait (`embargo` or
    /// `label_clock`) has matured, and learning nothing else.
    ///
    /// Returns the total number of held rows released across all streams.
    /// Validation and cap checks run before any stream is mutated so every
    /// refusal leaves the bank untouched.
    pub fn drain_to(&mut self, clock: ClockValue) -> PolarsResult<u64> {
        self.drain_to_selected(clock, None, None)
    }

    /// [`Self::drain_to`] narrowed to one spec and/or a subset of group keys.
    #[allow(clippy::needless_range_loop)]
    pub fn drain_to_selected(
        &mut self,
        clock: ClockValue,
        spec: Option<usize>,
        keys: Option<&[GroupKey]>,
    ) -> PolarsResult<u64> {
        self.refuse_if_broken()?;
        if let Some(si) = spec
            && si >= self.specs.len()
        {
            polars_bail!(ComputeError: "{}", spec_index_out_of_range(si, self.specs.len()));
        }

        let any_clocked = self.specs.iter().any(|s| s.clock.is_some());
        let mut selected = vec![false; self.specs.len()];
        match spec {
            Some(si) => selected[si] = true,
            None => {
                for (si, s) in self.specs.iter().enumerate() {
                    if s.clock.is_none() && any_clocked {
                        let any_held = self.states[si].values().any(|st| st.held_count() > 0);
                        if s.holds_rows() || any_held {
                            polars_bail!(ComputeError:
                                "bank: drain_to cannot advance both clocked specs and unclocked \
                                 spec {:?} (which delays rows on a row-count clock) in one call. \
                                 Pass spec= to drain each separately.",
                                s.name
                            );
                        }
                        continue;
                    }
                    selected[si] = true;
                }
            }
        }

        let key_set: Option<HashSet<&GroupKey>> = keys.map(|ks| ks.iter().collect());
        let mut targets: Vec<Vec<usize>> = vec![Vec::new(); self.specs.len()];

        // Phase 1: atomic validation of clock dtypes, bounds, monotonicity,
        // and finite arithmetic across every selected stream before mutation.
        for (si, &on) in selected.iter().enumerate() {
            if !on {
                continue;
            }
            let s = &self.specs[si];
            check_clock_dtype("drain_to", s, self.clock_dtypes[si].as_ref(), clock, true)?;
            for (at, (key, stream)) in self.states[si].iter().enumerate() {
                if let Some(filter) = &key_set
                    && !filter.contains(key)
                {
                    continue;
                }
                let grp = group_label(s, key);
                if let Err(msg) = stream.check_drain_clock(s, &self.clock_cfgs[si], clock, &grp) {
                    polars_bail!(ComputeError: "{msg}");
                }
                targets[si].push(at);
            }
        }

        // Phase 2: atomic cap / budget pre-pass on cloned copies for any
        // selected stream that holds rows and could exceed a model state cap,
        // hard-window budget, or `max_total_bytes`.
        let finite_total_cap = self.total.cap.filter(|c| c.is_finite());
        let mut need_prepass = vec![false; self.specs.len()];
        for (si, idxs) in targets.iter().enumerate() {
            if idxs.is_empty() {
                continue;
            }
            let s = &self.specs[si];
            let check_budget = s.model.window_budget().is_some();
            for &at in idxs {
                let (_, stream) = self.states[si].get_index(at).expect("checked");
                let held = stream.held_count();
                if held > 0
                    && (check_budget
                        || finite_total_cap.is_some()
                        || stream.could_pass_state_cap(held as usize)
                        || stream.counter_could_pass_chunk(s, held as usize))
                {
                    need_prepass[si] = true;
                    break;
                }
            }
        }
        // Include transitive `prior_from` parents of any pre-pass spec so
        // child copies see exact post-drain parent coefficients.
        let mut prepass_ancestors = need_prepass.clone();
        for si in 0..self.specs.len() {
            if need_prepass[si] {
                let mut cur = self.derived[si].prior_parent;
                while let Some(pi) = cur {
                    if selected[pi] {
                        prepass_ancestors[pi] = true;
                    }
                    cur = self.derived[pi].prior_parent;
                }
            }
        }
        if prepass_ancestors.iter().any(|&b| b) {
            let mut copies: HashMap<(usize, GroupKey), Stream> = HashMap::new();
            let mut held_delta: i128 = 0;
            for layer in &self.layers {
                for &si in layer {
                    if !prepass_ancestors[si] {
                        continue;
                    }
                    let s = &self.specs[si];
                    let formula_slots = s.targets.formula_slots();
                    let slots = (!formula_slots.is_empty()).then_some(formula_slots.as_slice());
                    for &at in &targets[si] {
                        let (key, stream) = self.states[si].get_index(at).expect("checked");
                        if stream.held_count() == 0 {
                            continue;
                        }
                        let gh = crate::stream::draw_group_hash(s, key);
                        let mut copy = Stream::restore_owned_for(s, gh, stream.save())
                            .map_err(|e| polars_err!(ComputeError: "{e}"))?;
                        copy.counter_run = crate::stream::CounterRun::Copy;
                        copy.set_refit_returned(
                            self.derived[si].returns_reservations && s.group.is_some(),
                        );
                        let parent_post = if self.derived[si].prior_parent.is_some() {
                            read_parent_post(
                                &self.specs,
                                &self.derived,
                                &self.states,
                                Some(&copies),
                                si,
                                key,
                            )
                        } else {
                            None
                        };
                        copy.drain_to(
                            s,
                            &self.clock_cfgs[si],
                            clock,
                            slots,
                            parent_post.as_deref(),
                        );
                        if need_prepass[si] {
                            if let Some((bytes, cadence)) = copy.window_over_budget() {
                                return Err(over_budget(s, key, bytes, cadence, None));
                            }
                            // The group's parts on its counter past its line.
                            if let Some(o) = copy.group_over() {
                                return Err(refusals::over_counter(
                                    s,
                                    key,
                                    &o,
                                    refusals::CapFound::BeforeLearning,
                                ));
                            }
                            if let Some((bytes, cap, owner)) = copy.state_over_cap(s) {
                                return Err(over_state_cap_before(s, key, bytes, cap, owner));
                            }
                            if finite_total_cap.is_some() {
                                let before = total::stream_held(stream) as i128;
                                let after = total::stream_held(&copy) as i128;
                                held_delta += after - before;
                            }
                        }
                        if self.derived[si].is_prior_parent {
                            copies.insert((si, key.clone()), copy);
                        }
                    }
                }
            }
            if let Some(cap) = finite_total_cap {
                let current = self.total_bytes();
                let projected = (current as i128 + held_delta).max(0) as u64;
                if (projected as f64) > cap && projected > current {
                    let (top_si, top_groups) = self
                        .states
                        .iter()
                        .enumerate()
                        .map(|(si, hm)| (si, hm.len()))
                        .max_by_key(|&(si, n)| self.total.fixed[si].saturating_mul(n as u64))
                        .unwrap_or((0, 0));
                    polars_bail!(ComputeError:
                        "bank: draining held rows would bring its groups' states to {projected} \
                         bytes in all, above max_total_bytes of {}, so the bank refused drain_to \
                         and left every stream as it was. The spec with the most is {:?}, with \
                         {top_groups} groups. Drop the groups the stream has finished with \
                         (drop_groups, or a group_close), or raise max_total_bytes (inf for no \
                         bound).",
                        crate::spec::num_label(cap),
                        self.specs[top_si].name
                    );
                }
            }
        }

        // Phase 3: mutate streams in topological layer order so `prior_from`
        // parents finish draining before their children read ready coefs.
        let mut total_released = 0u64;
        let mut places: Vec<Vec<usize>> = vec![Vec::new(); self.specs.len()];
        for layer in &self.layers {
            for &si in layer {
                if targets[si].is_empty() {
                    continue;
                }
                let formula_slots = self.specs[si].targets.formula_slots();
                let slots = (!formula_slots.is_empty()).then_some(formula_slots.as_slice());
                let returns_res = self.derived[si].returns_reservations;
                let parent_posts: Vec<Option<Vec<f64>>> = if self.derived[si].prior_parent.is_some()
                {
                    targets[si]
                        .iter()
                        .map(|&at| {
                            let (key, _) = self.states[si].get_index(at).expect("checked");
                            read_parent_post(
                                &self.specs,
                                &self.derived,
                                &self.states,
                                None,
                                si,
                                key,
                            )
                        })
                        .collect()
                } else {
                    Vec::new()
                };

                for (pos, &at) in targets[si].iter().enumerate() {
                    let parent_post = parent_posts.get(pos).and_then(Option::as_deref);
                    let (key, stream) = self.states[si].get_index_mut(at).expect("checked");
                    stream.set_refit_returned(returns_res && self.specs[si].group.is_some());
                    let held_before = if returns_res {
                        refit_release::held(stream)
                    } else {
                        0.0
                    };
                    // A copy ran this drain first and passed the group's
                    // line, so it reads its counter only for the notice.
                    stream.counter_run = if need_prepass[si] {
                        crate::stream::CounterRun::Checked
                    } else {
                        crate::stream::CounterRun::Guard
                    };
                    let n_rel = stream.drain_to(
                        &self.specs[si],
                        &self.clock_cfgs[si],
                        clock,
                        slots,
                        parent_post,
                    );
                    if returns_res {
                        let held_after = refit_release::held(stream);
                        self.refit_reserved[si] =
                            (self.refit_reserved[si] + held_after - held_before).max(0.0);
                    }
                    say_notices(&mut self.notices, &self.specs[si], key, stream);
                    total_released = total_released.saturating_add(n_rel);
                    places[si].push(at);
                }
            }
        }
        self.note_total(&places);
        Ok(total_released)
    }
}
