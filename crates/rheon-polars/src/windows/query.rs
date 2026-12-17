//! Read-only query path for zero-weight rows under `with_windows(..., like=spec)`.
//!
//! A zero-weight row counts in no clock, queue, cross-section, profile,
//! seasonal ring, step-back rule, state cap, or warning, and opens no group.
//! It reads each backward, cross-group, profile, and seasonal operator at its
//! own place in the stream without mutating any state; forward windows are
//! null because the spec never learns a zero-weight row's target.
//!
//! It is read as it arrives and waits for no stamp: at a stamp it shares, a
//! backward window under `closed="right"` or `"both"` gives it the stamp's
//! rows before it, `ties="prefix"`'s reading, whatever the kernel's `ties`.

use std::cmp::Ordering;

use super::*;

/// A zero-weight row presented to [`Windows::push_zero_weight`].
#[derive(Debug)]
pub struct ZeroRowIn<'a> {
    /// `None` on a row-count clock.
    pub clock: Option<ClockValue>,
    pub session: Option<u64>,
    /// Per operator input; not [`usable`] is missing.
    pub values: &'a [f64],
    /// Per list a cross operator reads its neighbors from.
    pub lists: &'a [Option<&'a [Option<String>]>],
}

/// Logical row `p` (`0` = oldest, `q.len() - 1` = newest) in a windowed queue.
#[inline]
fn queue_slot(q: &Queue, p: usize) -> (&Stack, usize) {
    let nf = q.front.len();
    if p < nf {
        (&q.front, nf - 1 - p)
    } else {
        (&q.back, p - nf)
    }
}

/// Read-only fold of `q`'s rows `from_p..q.len()` for operator `j`, matching
/// [`Queue::sum_op`] and [`Queue::sum_after_op`] without mutating `q`.
fn sum_range_readonly<const W: bool>(
    q: &Queue,
    k: &KernelDef,
    j: usize,
    from_p: usize,
    decay: &mut DecayMemo,
) -> Option<(Acc, f64)> {
    let nf = q.front.len();
    let nb = q.back.len();
    let total = nf + nb;
    if from_p >= total {
        return None;
    }
    let var = W && q.var[j];
    let point = q.is_point(j);
    if from_p < nf {
        let fi = nf - 1 - from_p;
        let a = (q.front.sum::<W>(fi, j), q.front.at(fi, j));
        return Some(match nb.checked_sub(1) {
            Some(last) => {
                let b = (q.back.sum::<W>(last, j), q.back.at(last, j));
                if point {
                    then_point(k, decay, a.0, a.1, b.0, b.1)
                } else {
                    then(k, decay, a.0, a.1, b.0, b.1, var)
                }
            }
            None => a,
        });
    }
    let bi = from_p - nf;
    let mut acc = q.back.own::<W>(bi, j);
    let mut at = q.back.tau[bi];
    for i in (bi + 1)..nb {
        let own = q.back.own::<W>(i, j);
        let tau = q.back.tau[i];
        (acc, at) = if point {
            then_point(k, decay, acc, at, own, tau)
        } else {
            then(k, decay, acc, at, own, tau, var)
        };
    }
    Some((acc, at))
}

/// Exact quantile of sorted finite `vals` matching [`OrdSide::quantile`].
fn exact_quantile_sorted(vals: &[f64], p: f64, interp: Interp) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    let n = vals.len();
    let last = n - 1;
    let h = (n as f64 - 1.0) * p;
    match interp {
        Interp::Nearest => vals[(h.round() as usize).min(last)],
        Interp::Lower => vals[(h.floor() as usize).min(last)],
        Interp::Higher => vals[(h.ceil() as usize).min(last)],
        Interp::Equiprobable => {
            let idx = ((n as f64 * p).ceil() - 1.0).max(0.0) as usize;
            vals[idx.min(last)]
        }
        Interp::Midpoint | Interp::Linear => {
            let lo = (h.floor() as usize).min(last);
            let hi = (h.ceil() as usize).min(last);
            let a = vals[lo];
            let b = vals[hi];
            if a == b {
                a
            } else if interp == Interp::Midpoint {
                (a + b) / 2.0
            } else {
                (h - lo as f64) * (b - a) + a
            }
        }
    }
}

/// Exact rank of `x` against positive-weight window values `vals` (treated as
/// non-member, matching [`cross::order::rank_of`] and [`OrdSide::rank`]).
fn exact_rank_against(vals: &[f64], x: f64, method: RankMethod) -> f64 {
    if !usable(x) || vals.is_empty() {
        return f64::NAN;
    }
    let mut less: u32 = 0;
    let mut tied: u32 = 0;
    let mut below: Vec<f64> = Vec::new();
    for &v in vals {
        if v < x {
            less += 1;
            if method == RankMethod::Dense {
                // Canonicalize -0.0 to +0.0 so -0.0 and +0.0 form one distinct value.
                below.push(if v == 0.0 { 0.0 } else { v });
            }
        } else if v == x {
            tied += 1;
        }
    }
    let e = tied + 1;
    match method {
        RankMethod::Average => f64::from(less) + f64::from(e + 1) * 0.5,
        RankMethod::Min => f64::from(less + 1),
        RankMethod::Max => f64::from(less + e),
        RankMethod::Dense => {
            below.sort_by(f64::total_cmp);
            below.dedup_by(|a, b| a.to_bits() == b.to_bits());
            f64::from(below.len() as u32 + 1)
        }
        RankMethod::Ordinal => f64::NAN,
    }
}

/// Read-only evaluation of one unwindowed backward kernel at `(q_tau, q_clock)`.
#[allow(clippy::too_many_arguments)]
fn query_unwindowed<const W: bool>(
    k: &KernelDef,
    ops: &[OpDef],
    members: &[usize],
    moments_defs: &[MomentsDef],
    g: &Group,
    ki: usize,
    q_tau: f64,
    q_clock: ClockValue,
    out: &mut [f64],
) {
    let q = &g.queues[ki];
    let sw = sum_w::<W>();
    let span = q_tau;
    for (j, &o) in members.iter().enumerate() {
        let op = &ops[o];
        out[j] = match op.stat {
            Stat::Moments => moments_defs
                .iter()
                .position(|d| d.op == o)
                .map_or(f64::NAN, |mi| g.moments[mi].read(q_clock)),
            Stat::Max | Stat::Min => {
                let (x, n) = q.ext(j).running();
                if n < f64::from(op.min_samples) {
                    f64::NAN
                } else {
                    x
                }
            }
            Stat::Quantile => {
                if q.total.is_empty() {
                    f64::NAN
                } else {
                    let sum = Acc::read(&q.total[j * sw..], W);
                    if sum.n < f64::from(op.min_samples) {
                        f64::NAN
                    } else {
                        let p = op.quantile.expect("a quantile has a level");
                        q.quantile(k, j, p, op.quantile_center, None)
                            .unwrap_or(f64::NAN)
                    }
                }
            }
            Stat::PointMean => {
                if q.total.is_empty() {
                    empty_value(op)
                } else {
                    let sum = Acc::read(&q.total[j * sw..], W);
                    value_of(k, op, sum, span)
                }
            }
            Stat::Mean | Stat::Var | Stat::Std => {
                if q.total.is_empty() {
                    empty_value(op)
                } else {
                    let sum = Acc::read(&q.total[j * sw..], W);
                    value_of(k, op, sum, span)
                }
            }
            Stat::Sum | Stat::Rate => {
                if q.total.is_empty() {
                    empty_value(op)
                } else {
                    let sum = Acc::read(&q.total[j * sw..], W);
                    let at = q.total_at_op.get(j).copied().unwrap_or(q.total_at);
                    let d = k.discount((q_tau - at).max(0.0));
                    value_of(k, op, sum.scaled(d, op.stat.is_var()), span)
                }
            }
            Stat::ExactQuantile | Stat::ExactRank => f64::NAN,
        };
    }
}

/// Read-only evaluation of one windowed backward kernel at `(q_tau, q_off, q_form, q_clock)`.
#[allow(clippy::too_many_arguments)]
fn query_windowed<const W: bool>(
    k: &KernelDef,
    ops: &[OpDef],
    members: &[usize],
    moments_defs: &[MomentsDef],
    g: &Group,
    ki: usize,
    q_tau: f64,
    q_off: i64,
    q_form: OffForm,
    q_clock: ClockValue,
    row_values: &[f64],
    out: &mut [f64],
) {
    let q = &g.queues[ki];
    let w = k.window_size.expect("windowed kernel");
    let far = k.closed.far(Direction::Backward);
    let total = q.len();
    let mut skip = 0usize;
    while skip < total {
        let (st, idx) = queue_slot(q, skip);
        let age = gap(q_form, st.off[idx], q_off).cmp_window(k);
        let stale = if far {
            age == Ordering::Greater
        } else {
            age != Ordering::Less
        };
        if !stale {
            break;
        }
        skip += 1;
    }
    let span = w.min(q_tau);
    let edge = q_tau - w;
    let mut decay = DecayMemo::default();
    for (j, &o) in members.iter().enumerate() {
        let op = &ops[o];
        if op.stat == Stat::Moments {
            out[j] = moments_defs
                .iter()
                .position(|d| d.op == o)
                .map_or(f64::NAN, |mi| g.moments[mi].read(q_clock));
            continue;
        }
        if skip == total {
            out[j] = empty_value(op);
            continue;
        }
        out[j] = match op.stat {
            Stat::Max | Stat::Min => {
                let is_max = op.stat == Stat::Max;
                let mut best = f64::NAN;
                let mut n = 0u32;
                for p in skip..total {
                    let (st, idx) = queue_slot(q, p);
                    let x = st.x::<W>(idx, j);
                    if !x.is_nan() {
                        n = n.saturating_add(1);
                        best = extrema::pick(is_max, false, best, x);
                    }
                }
                if n < op.min_samples { f64::NAN } else { best }
            }
            Stat::ExactQuantile => {
                let mut vals = Vec::with_capacity(total - skip);
                for p in skip..total {
                    let (st, idx) = queue_slot(q, p);
                    let x = st.x::<W>(idx, j);
                    if !x.is_nan() {
                        vals.push(x);
                    }
                }
                if (vals.len() as u32) < op.min_samples {
                    f64::NAN
                } else {
                    vals.sort_by(f64::total_cmp);
                    let p = op.quantile.expect("an exact quantile has a level");
                    let interp = op.interpolation.unwrap_or(Interp::Nearest);
                    exact_quantile_sorted(&vals, p, interp)
                }
            }
            Stat::ExactRank => {
                let qx = row_values[op.input];
                if !usable(qx) {
                    f64::NAN
                } else {
                    let mut vals = Vec::with_capacity(total - skip);
                    for p in skip..total {
                        let (st, idx) = queue_slot(q, p);
                        let x = st.x::<W>(idx, j);
                        if !x.is_nan() {
                            vals.push(x);
                        }
                    }
                    if (vals.len() as u32) < op.min_samples {
                        f64::NAN
                    } else {
                        let method = op.rank_method.unwrap_or(RankMethod::Average);
                        exact_rank_against(&vals, qx, method)
                    }
                }
            }
            Stat::Quantile => {
                let level = op.quantile.expect("a quantile has a level");
                let center = op.quantile_center;
                if skip == 0 {
                    let n = sum_range_readonly::<W>(q, k, j, 0, &mut decay).map_or(0.0, |s| s.0.n);
                    if n < f64::from(op.min_samples) {
                        f64::NAN
                    } else {
                        q.quantile(k, j, level, center, None).unwrap_or(f64::NAN)
                    }
                } else {
                    let mut tmp = QSide::with_origin(q.quant_origin(j));
                    let mut n = 0u32;
                    for p in skip..total {
                        let (st, idx) = queue_slot(q, p);
                        let x = st.x::<W>(idx, j);
                        if !x.is_nan() {
                            n = n.saturating_add(1);
                            tmp.push(k, center, st.tau[idx], x);
                        }
                    }
                    if n < op.min_samples {
                        f64::NAN
                    } else {
                        tmp.read(k, center, level, None).unwrap_or(f64::NAN)
                    }
                }
            }
            Stat::PointMean => match sum_range_readonly::<W>(q, k, j, skip, &mut decay) {
                Some((sum, _)) => value_of(k, op, sum, span),
                None => empty_value(op),
            },
            Stat::Mean | Stat::Var | Stat::Std => {
                let var = op.stat.is_var();
                let first_valued = (skip..total).find(|&p| {
                    let (st, idx) = queue_slot(q, p);
                    !st.x::<W>(idx, j).is_nan()
                });
                let Some(fv) = first_valued else {
                    out[j] = empty_value(op);
                    continue;
                };
                let (st, idx) = queue_slot(q, fv);
                let on_edge = gap(q_form, st.off[idx], q_off).cmp_window(k) == Ordering::Equal;
                let start = st.start::<W>(idx, j);
                let a = if on_edge || start < edge {
                    let end = st.end[idx];
                    let x = st.x::<W>(idx, j);
                    let (mut a, from) = sum_range_readonly::<W>(q, k, j, fv + 1, &mut decay)
                        .unwrap_or((Acc::default(), end));
                    let m = if on_edge {
                        0.0
                    } else {
                        mass_between_in(k, &mut decay, from, start.max(edge), end)
                    };
                    a = a.plus(Acc::held(x, m, var), var);
                    a
                } else {
                    match sum_range_readonly::<W>(q, k, j, skip, &mut decay) {
                        Some((sum, _)) => sum,
                        None => {
                            out[j] = empty_value(op);
                            continue;
                        }
                    }
                };
                value_of(k, op, a, span)
            }
            Stat::Sum | Stat::Rate => match sum_range_readonly::<W>(q, k, j, skip, &mut decay) {
                Some((sum, at)) => {
                    let d = k.discount((q_tau - at).max(0.0));
                    value_of(k, op, sum.scaled(d, false), span)
                }
                None => empty_value(op),
            },
            Stat::Moments => unreachable!("handled above"),
        };
    }
}

impl Windows {
    /// Feed a zero-weight row without mutating any clock, group, queue,
    /// cross-section, profile, or seasonal ring. `gi` is `Some` when the row's
    /// group already exists in the core and `None` for an unseen group (which
    /// is never created).
    #[inline(never)]
    pub fn push_zero_weight(&mut self, gi: Option<usize>, row: &ZeroRowIn<'_>) {
        self.scratch();
        let seq = self.next_seq;
        let stream_session = if self.grouped { None } else { row.session };
        let adv = self
            .shared
            .clone()
            .advance_scoring(&self.clock_cfg, row.clock, stream_session);
        let broke_stream = adv.reset || adv.session_changed || adv.capped;

        let g_ref = gi.map(|idx| &self.groups[idx]);
        let (broke_group, step_back) = match g_ref {
            None => (true, false),
            Some(g) => {
                let own = g
                    .clock
                    .clone()
                    .advance_scoring(&self.clock_cfg, row.clock, row.session);
                let silent_cut = self.clock_cfg.gap_cap.is_finite()
                    && row.clock.is_some_and(|now| {
                        g.last_raw
                            .is_some_and(|last| past_cap(now, last, self.clock_cfg.gap_cap))
                    });
                let broke = broke_stream
                    || own.reset
                    || own.session_changed
                    || own.capped
                    || silent_cut
                    || g.restart
                    || !g.clock.started();
                let back = !broke
                    && row
                        .clock
                        .is_some_and(|now| g.stamp.is_some_and(|last| now.is_before(last)));
                (broke, back)
            }
        };

        let mut out_stack = [f64::NAN; 16];
        let mut out_heap = Vec::new();
        let out: &mut [f64] = if self.n_outputs <= out_stack.len() {
            &mut out_stack[..self.n_outputs]
        } else {
            out_heap.resize(self.n_outputs, f64::NAN);
            &mut out_heap
        };
        let mut drop_row = false;

        // Forward kernels stay NaN (`accept = false`) and never drop.
        // Backward kernels:
        let mut vals_stack = [f64::NAN; 16];
        let mut vals_heap = Vec::new();
        for &ki in &self.derived.backward {
            let ki = ki as usize;
            let k = &self.kernels[ki];
            let m = &self.members[ki];
            let vals_buf: &mut [f64] = if m.len() <= vals_stack.len() {
                vals_stack[..m.len()].fill(f64::NAN);
                &mut vals_stack[..m.len()]
            } else {
                vals_heap.clear();
                vals_heap.resize(m.len(), f64::NAN);
                &mut vals_heap
            };

            let Some(g) = g_ref.filter(|_| !broke_group) else {
                let complete = k.window_size.is_none();
                for &o in m {
                    let op = &self.ops[o];
                    if !complete && op.partial == Partial::Drop {
                        drop_row = true;
                    }
                    if complete || op.partial == Partial::Keep {
                        out[o] = empty_value(op);
                    }
                }
                continue;
            };

            let near = k.closed.near(Direction::Backward);
            let (q_tau, q_off, q_form, q_clock, same_stamp, finite) = match row.clock {
                Some(_) if step_back => (
                    g.tau,
                    g.off,
                    g.form,
                    g.stamp.unwrap_or(ClockValue::F64(g.tau)),
                    false,
                    true,
                ),
                Some(now) => {
                    let tau = match g.origin {
                        Some(origin) => elapsed(now, origin),
                        None => g.tau,
                    };
                    let (off, form) = match now {
                        ClockValue::Ns(c) => (c, OffForm::Ns),
                        ClockValue::I64(c) => (c, OffForm::Int),
                        ClockValue::F64(c) => (c.to_bits() as i64, OffForm::Bits),
                    };
                    (tau, off, form, now, g.stamp == Some(now), tau.is_finite())
                }
                None => {
                    let tau = if near { g.tau } else { g.tau + 1.0 };
                    (
                        tau,
                        tau.to_bits() as i64,
                        OffForm::Bits,
                        ClockValue::F64(tau),
                        false,
                        tau.is_finite(),
                    )
                }
            };

            if !finite {
                let complete = k.window_size.is_none();
                for &o in m {
                    let op = &self.ops[o];
                    if !complete && op.partial == Partial::Drop {
                        drop_row = true;
                    }
                    if complete || op.partial == Partial::Keep {
                        out[o] = empty_value(op);
                    }
                }
                continue;
            }

            let complete = complete_at(k, &g.queues[ki], q_tau, q_off, q_form);
            if same_stamp && !near {
                vals_buf.copy_from_slice(&g.stamp_values[ki]);
            } else if k.window_size.is_none() {
                if g.queues[ki].wide() {
                    query_unwindowed::<true>(
                        k,
                        &self.ops,
                        m,
                        &self.moments,
                        g,
                        ki,
                        q_tau,
                        q_clock,
                        vals_buf,
                    );
                } else {
                    query_unwindowed::<false>(
                        k,
                        &self.ops,
                        m,
                        &self.moments,
                        g,
                        ki,
                        q_tau,
                        q_clock,
                        vals_buf,
                    );
                }
            } else if g.queues[ki].wide() {
                query_windowed::<true>(
                    k,
                    &self.ops,
                    m,
                    &self.moments,
                    g,
                    ki,
                    q_tau,
                    q_off,
                    q_form,
                    q_clock,
                    row.values,
                    vals_buf,
                );
            } else {
                query_windowed::<false>(
                    k,
                    &self.ops,
                    m,
                    &self.moments,
                    g,
                    ki,
                    q_tau,
                    q_off,
                    q_form,
                    q_clock,
                    row.values,
                    vals_buf,
                );
            }

            for (j, &o) in m.iter().enumerate() {
                let op = &self.ops[o];
                if !complete && op.partial == Partial::Drop {
                    drop_row = true;
                }
                if complete || op.partial == Partial::Keep {
                    out[o] = vals_buf[j];
                }
            }
        }

        // Cross-group operators:
        if let Some(c) = &self.cross {
            let index = &self.index;
            let find = |k: &str| index.get(k).copied();
            c.query_zero_weight(row, gi, broke_stream, &find, out, self.clock_cfg.gap_cap);
        }

        // Profile operators (span gaps and session changes):
        if !self.profiles.is_empty() {
            let prof_out = profile::Out {
                defs: &self.profiles,
                first: self.ops.len() + self.cross.as_ref().map_or(0, |c| c.defs().len()),
            };
            profile::query_zero_weight(&prof_out, g_ref, row.clock, out);
        }

        // Seasonal operators (STL / MSTL):
        if !self.seasonals.is_empty() {
            let seas_out = seasonal::Out {
                defs: &self.seasonals,
                first: self.ops.len()
                    + self.cross.as_ref().map_or(0, |c| c.defs().len())
                    + self.profiles.len(),
            };
            seasonal::query_zero_weight(&seas_out, g_ref, broke_group, out);
        }

        // Append held slot in exact input order; zero-weight row resolves immediately.
        self.next_seq += 1;
        for &v in out.iter() {
            self.held_values.push_back(v);
        }
        self.held_meta.push_back(Meta {
            open: 0,
            accept: false,
            drop: drop_row,
        });
        if self.cross.is_some() {
            self.zero_weight_seqs.push_back(seq);
        }
        self.advance_ready();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::windows::{
        CROSS_STATE_BYTES, CrossClosed, CrossDef, CrossStat, Interp, RankMethod, RowIn,
    };
    use rheon_core::ClockCfg;

    /// Per-row `Windows::check()` and msgpack round-trip invariant hold at EVERY
    /// step while zero-weight rows interleave with positive-weight rows inside open
    /// cross-group stamps and forward windows.
    #[test]
    fn per_row_check_and_msgpack_roundtrip_with_cross_and_forward_zero_weight() {
        let kernels = vec![
            KernelDef {
                direction: Direction::Backward,
                half_life: 5.0,
                window_size: Some(3.0),
                window_ns: None,
                closed: Closed::Right,
                since: None,
                ties: crate::windows::Ties::Instant,
            },
            KernelDef {
                direction: Direction::Forward,
                half_life: 5.0,
                window_size: Some(3.0),
                window_ns: None,
                closed: Closed::Right,
                since: None,
                ties: crate::windows::Ties::Instant,
            },
        ];
        let ops = vec![
            OpDef {
                kernel: 0,
                stat: Stat::Mean,
                input: 0,
                min_samples: 1,
                partial: Partial::Keep,
                bias: false,
                quantile: None,
                max_state_bytes: None,
                interpolation: None,
                rank_method: None,
                quantile_center: QuantileCenter::default(),
            },
            OpDef {
                kernel: 1,
                stat: Stat::Mean,
                input: 0,
                min_samples: 1,
                partial: Partial::Null,
                bias: false,
                quantile: None,
                max_state_bytes: None,
                interpolation: None,
                rank_method: None,
                quantile_center: QuantileCenter::default(),
            },
        ];
        let cross = vec![
            CrossDef {
                stat: CrossStat::Mean,
                closed: CrossClosed::Right,
                input: 0,
                weight: None,
                bias: false,
                cap: CROSS_STATE_BYTES,
                rank: RankMethod::Average,
                descending: false,
                quantile: 0.5,
                interpolation: Interp::Nearest,
                neighbors: None,
                pick: None,
                carry: false,
                max_age: None,
                max_age_ns: None,
            },
            CrossDef {
                stat: CrossStat::Rank,
                closed: CrossClosed::Left,
                input: 0,
                weight: None,
                bias: false,
                cap: CROSS_STATE_BYTES,
                rank: RankMethod::Average,
                descending: false,
                quantile: 0.5,
                interpolation: Interp::Nearest,
                neighbors: None,
                pick: None,
                carry: false,
                max_age: None,
                max_age_ns: None,
            },
        ];
        let cfg = ClockCfg {
            gap_cap: 100.0,
            ..ClockCfg::default()
        };
        let mut core = Windows::with_cross(kernels, ops, cross, cfg).unwrap();
        core.set_grouped(true);

        // Interleave positive-weight and zero-weight rows at tied stamps and new stamps.
        let stream = [
            ("a", 1.0, 10.0, true),
            ("b", 1.0, 999.0, false), // zero-weight inside open stamp t=1
            ("c", 1.0, 20.0, true),
            ("ghost", 1.0, 500.0, false), // unseen group zero-weight inside open stamp t=1
            ("a", 2.0, 30.0, true),
            ("b", 2.0, 40.0, true),
            ("c", 2.5, 777.0, false), // zero-weight at new stamp t=2.5 (does NOT close t=2)
            ("a", 2.0, 35.0, true),   // still at t=2 because t=2.5 had weight 0!
            ("b", 5.0, 50.0, true),
            ("a", 5.0, 60.0, true),
        ];

        let mut out = vec![Vec::<f64>::new(); 4];
        for (idx, &(g, t, x, positive)) in stream.iter().enumerate() {
            if positive {
                let gi = core.group(Some(g));
                core.push(&RowIn {
                    group: gi,
                    clock: Some(ClockValue::F64(t)),
                    session: None,
                    values: &[x],
                    accept: true,
                    lists: &[],
                })
                .unwrap();
            } else {
                let existing = core.index.get(g).copied();
                core.push_zero_weight(
                    existing,
                    &ZeroRowIn {
                        clock: Some(ClockValue::F64(t)),
                        session: None,
                        values: &[x],
                        lists: &[],
                    },
                );
            }
            core.check().unwrap();
            let bytes = rmp_serde::to_vec_named(&core).unwrap();
            let back: Windows = rmp_serde::from_slice(&bytes).unwrap();
            back.check().unwrap();
            assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), bytes, "row {idx}");
            let e = core.drain();
            for (o, col) in e.values.iter().enumerate() {
                out[o].extend(col);
            }
        }
        let e = core.finish();
        for (o, col) in e.values.iter().enumerate() {
            out[o].extend(col);
        }
        assert_eq!(out[0].len(), stream.len());
        // "ghost" was never created in the core.
        assert_eq!(core.group_keys_len().0, 3);
        // Row 6 (t=2.5, w=0) saw t=2's cross-section under closed="left" and NaN under closed="right".
        assert!(out[2][6].is_nan());
        // Row 0 (t=1, a, x=10) & Row 2 (t=1, c, x=20) saw cross_mean = 15.0 (ignoring rows 1 & 3!).
        assert_eq!(out[2][0], 15.0);
        assert_eq!(out[2][2], 15.0);
        // Row 1 (t=1, w=0, after row 0 only) saw 1 positive member -> NaN; Row 3 (after rows 0 & 2) saw 15.0.
        assert!(out[2][1].is_nan());
        assert_eq!(out[2][3], 15.0);
        // Forward window on zero-weight rows is NaN (`accept = false`).
        for &zi in &[1, 3, 6] {
            assert!(out[1][zi].is_nan(), "forward window on row {zi}");
        }
    }
}
