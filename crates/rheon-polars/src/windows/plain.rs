//! The plain run's row loop (docs/PLAN.md task 429).
//!
//! [`Windows::push`] decides, for every row, what the clocks make of it, whether a
//! window ended, which stamp it belongs to and which group's queues it
//! joins, though a stream in one group whose clock steps forward within the
//! cap and its session has none of those to decide, whatever its inputs hold.
//! This is that stream's loop: a block of up to [`BLOCK`] such rows is found
//! in one pass over its clock, and every backward kernel without a window is
//! then folded over the block one operator at a time, the distance to the
//! row before and the two decays it asks for taken once for the kernel, not
//! once for each of its operators. A row at the stamp of the one before it
//! (a tie) takes no read of its own, as in `push`: the stamp's rows share
//! the read made as the next stamp arrives, or before the stamp's first row
//! joins under `"left"` and `"none"`. A null input adds nothing to its
//! operator and moves nothing it holds. Every number is the one `push` makes,
//! by the same functions ([`Acc::scaled`], [`Acc::plus`], [`value_of`],
//! [`mass_held_to`], [`KernelDef::discount_in`]) applied in the same order to
//! the same doubles, so a run of the plain loop and a run of `push` are equal
//! to the bit in every output and every byte of the saved state; the block
//! ends at the first row that is not plain, which `push` takes, and the loop
//! goes on after it. A forward kernel (task 441) is taken the same way: a
//! row of a block closes the windows it reaches past and joins the kernel's
//! queue by [`forward_step`], the function `push` calls for it, a row at a
//! time and a kernel over the whole block (the block's rows wait first, none
//! closing a window of its own or a later row's), so the two cannot differ. `crates/rheon-polars/tests/window_plain.rs` holds the
//! two to it.
//!
//! A clock of integers takes the same loop as a datetime or a float one: its
//! step is the integers' difference, its cap test the exact one of
//! [`past_cap`]. A row-count clock (a chunk with no clock column, task 442) is a
//! stamp of its own at every row, a step of 1 from the row before, and its policy
//! time the group's plus 1 added row by row as `push` adds it; a backward window
//! that waits for the next stamp is read as its row joins, the end of `push` for
//! such a row ([`Windows::count_block`], [`Windows::count_pass`]).
//!
//! With several groups, a row that starts its group's windows over -- a step forward
//! past the cap, or the first row after a cut -- ends a segment of its group's rows
//! in the pass and begins the next: the group's windows end where its last row left
//! them (unless they ended already), the group restarts, and the row goes through
//! every backward kernel's queue as the first row of a group does in `push`,
//! whatever the kernel. The stream's step must be within the cap, or `push` ends
//! every group's windows. With one group such a row stays `push`'s: measured, a
//! block of its own costs what `push` does.
//!
//! With several groups (task 431) a pass finds the plain rows in any of them,
//! in row order: the stream's clock steps forward, and each row is a step
//! forward within the cap and the session of its own group, which already has
//! a row. A group's rows are its own whatever the rows of the other groups
//! between them do, so the pass then takes each group over all its rows in it,
//! as the block does one group's, and leaves the stream as the rows in order
//! would have left it. Three things `push` does at each row are done once, at
//! the pass's end, because nothing a row of another group does can change
//! them: a group's pending windows are read at its stamp when a later stamp
//! has passed it (a read of a group nothing touches in between is the same
//! whenever it is made), the groups' places in the silent list follow the
//! order of their last rows, and the groups the last row's clock shows silent
//! past the cap are cut (cut sooner, a group's windows would be read and
//! ended the same, and a row of its own after the cut would have been past
//! the cap and not in the pass).

use super::*;

/// Rows a block holds: the buffers it keeps (a few doubles a row) stay in
/// the first level of the cache.
const BLOCK: usize = 1024;

/// Rows a pass over several groups holds: its buffers are a few doubles a
/// row, and a group's rows in it are the more the longer it is; this keeps
/// the scratch of a core about 2 MB (3 MB at 10,000 groups), where 2^18 rows
/// held 7 to 20 MB, and the groups' rows are run in segments of a block.
const PASS: usize = 1 << 16;

/// What the plain loop keeps between blocks, none of it state.
#[derive(Debug, Clone, Default)]
pub(super) struct Bufs {
    /// The block's policy times.
    tau: Vec<f64>,
    /// A kernel's decay across each row's step.
    f: Vec<f64>,
    /// A kernel's mass of each row's step.
    m: Vec<f64>,
    /// A rate's mass over the span each step's read has.
    rate: Vec<f64>,
    /// Per operator of a kernel, where its running sums are anchored.
    anchor: Vec<f64>,
    /// Per row, whether its stamp is a new one: not the stamp of the row before.
    new: Vec<bool>,
    /// Per row, its raw clock as a window's edge is decided from it.
    off: Vec<i64>,
    /// Per row, its `seq`.
    seq: Vec<u64>,
    /// The held indices of the group's rows pending from before a run.
    pending: Vec<usize>,
}

/// What a core's definitions say once, for the rows that follow: derived
/// when the core is built or read back, never saved.
#[derive(Debug, Clone, Default)]
pub(super) struct Derived {
    /// Whether the rest is worked out.
    pub(super) ready: bool,
    /// Backward windows that wait for the next distinct stamp ([`Closed::near`]):
    /// 1 if any kernel's does, else 0.
    pub(super) n_wait: u32,
    /// The indices of the forward kernels and of the backward ones.
    pub(super) forward: Vec<u32>,
    pub(super) backward: Vec<u32>,
    /// The plain loop is switched off (`Windows::set_plain_run`).
    pub(super) off: bool,
    /// A kernel the plain loop does not take: one with a `since` event, or
    /// a windowed extremum, whose queue's bytes are checked a row at a time
    /// (task 561). Its core's rows are all `push`'s.
    pub(super) push_only: bool,
    /// A backward kernel reads each row's window as the row joins
    /// ([`KernelDef::reads_at_row`], `ties = "prefix"`).
    pub(super) at_row: bool,
    /// Per kernel, its cap on a group's queue in rows (`extrema::cap_of`).
    pub(super) cap_rows: Vec<Option<usize>>,
    /// Per kernel, whether the plain loop folds it a block at a time
    /// ([`fast_kernel`]): asked of every kernel at every group's run, which
    /// at one row a group is every row.
    pub(super) fast: Vec<bool>,
    /// Rows the plain loop has taken since the core was built or read back.
    taken: u64,
    bufs: Bufs,
    multi: Multi,
}

impl PartialEq for Derived {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Derived {
    pub(super) fn of(
        kernels: &[KernelDef],
        ops: &[OpDef],
        members: &[Vec<usize>],
        off: bool,
    ) -> Self {
        let n_wait = u32::from(kernels.iter().any(KernelDef::waits));
        let cap_rows: Vec<Option<usize>> = (0..kernels.len())
            .map(|ki| {
                let cap = extrema::cap_of(&kernels[ki], ops, &members[ki])?;
                let m = &members[ki];
                let wide = m.iter().any(|&o| ops[o].stat.is_var());
                let ext = m.iter().filter(|&&o| ops[o].stat.is_extremum()).count();
                let ord = m.iter().filter(|&&o| ops[o].stat.is_exact_order()).count();
                let row = extrema::row_bytes_with_ord(m.len(), wide, ext, ord) as u64;
                Some(usize::try_from(cap / row).unwrap_or(usize::MAX))
            })
            .collect();
        // A kernel under `ties = "prefix"` is `push`'s alone: the plain loop
        // reads a stamp's rows together.
        let push_only = kernels
            .iter()
            .any(|k| k.since.is_some() || k.ties == Ties::Prefix)
            || cap_rows.iter().any(Option::is_some)
            || ops.iter().any(|o| o.stat == Stat::PointMean);
        let fast = (0..kernels.len())
            .map(|ki| fast_kernel(&kernels[ki], &members[ki], ops))
            .collect();
        let of = |d: Direction| {
            (0..kernels.len())
                .filter(|&ki| kernels[ki].direction == d)
                .map(|ki| ki as u32)
                .collect::<Vec<_>>()
        };
        Derived {
            ready: true,
            forward: of(Direction::Forward),
            backward: of(Direction::Backward),
            n_wait,
            off,
            push_only,
            at_row: kernels.iter().any(KernelDef::reads_at_row),
            cap_rows,
            fast,
            taken: 0,
            bufs: Bufs::default(),
            multi: Multi::default(),
        }
    }
}

/// The rows [`Windows::push_plain`] is offered: a chunk's columns, read from
/// `start` on.
pub(crate) struct PlainRows<'a> {
    /// The group every row of the chunk is in (from [`Windows::group`]).
    pub group: usize,
    pub start: usize,
    /// The chunk's clock column; `None` on a row-count clock (task 442).
    pub clock: Option<&'a [ClockValue]>,
    /// The chunk's rows.
    pub len: usize,
    pub session: Option<&'a [u64]>,
    /// Per operator input, every row of the chunk (NaN for none).
    pub values: &'a [&'a [f64]],
    /// Per `like=` column, as `values`: a row is accepted where all are usable.
    pub accepts: &'a [Vec<f64>],
    /// The rows' group keys, where there is a group column: a block of one
    /// group ends at a row of another key, and a pass over several groups at
    /// a row of a group the core has not made.
    pub keys: Option<&'a ChunkKeys>,
}

/// One operator's fold over a block. `NEAR`: its kernel's windows wait for
/// the next distinct stamp. `TIES`: some row of the block repeats the stamp
/// before it. `NULLS`: some input of the block is not usable. `AFTER`: a row-count
/// clock under a `NEAR` kernel, where each row's own window is read once the row
/// has joined (`NEAR` itself is off: no row waits). See [`Windows::plain_block`].
#[allow(clippy::too_many_arguments)]
#[inline]
fn fold_op<const NEAR: bool, const TIES: bool, const NULLS: bool, const AFTER: bool>(
    k: &KernelDef,
    op: &OpDef,
    var: bool,
    wide: bool,
    total: &mut [f64],
    x: &[f64],
    steps: Steps<'_>,
    decay: &mut DecayMemo,
    out: &mut [f64],
    o: usize,
    n_out: usize,
    rows_at: Rows<'_>,
    stamp: &mut f64,
    last_valued: &mut f64,
    anchor_io: &mut f64,
) {
    let mut acc = Acc::read(total, wide);
    // Where the sums are anchored: the operator's last row that added to
    // them, as `Queue::push` keeps it (`then_by`), not the kernel's newest.
    let mut anchor = *anchor_io;
    let weighs = op.stat.weighs_held();
    let rate = op.stat == Stat::Rate;
    let read = |a: Acc, r: usize| -> f64 {
        if rate {
            if a.n < f64::from(op.min_samples) {
                f64::NAN
            } else {
                rate_of(a, steps.rate[r])
            }
        } else {
            value_of(k, op, a, 0.0)
        }
    };
    // A mean and a variance are ratios of the sums, read where the sums are
    // anchored; a sum and a rate are seen from the time read, `t`, as
    // `read_backward` reads them: by the step's own discount `f` where the
    // sums are at the kernel's last time `before`, as the kernel's are.
    let seen = |acc: Acc, anchor: f64, t: f64, before: f64, f: f64, decay: &mut DecayMemo| {
        if weighs || anchor == t {
            acc
        } else if anchor == before {
            acc.scaled(f, var)
        } else {
            acc.scaled(k.discount_in(t - anchor, decay), var)
        }
    };
    // Where the stamp the next read is of begins, among the block's rows: -1
    // for the rows pending from before the block, which it includes.
    let mut began: isize = -1;
    let mut lv = *last_valued;
    let mut cur = *stamp;
    for (r, &xr) in x.iter().enumerate() {
        let f = steps.f[r];
        let before = if r == 0 {
            steps.before
        } else {
            steps.tau[r - 1]
        };
        let t = steps.tau[r];
        let is_new = !TIES || steps.new[r];
        // Under "left" and "none" the stamp's window is read before its first
        // row joins, from the sums a step older than the row; its other rows
        // are written the same. Under "right" and "both" the previous stamp's
        // window is read as the new one arrives, from the sums as they stand
        // at the previous stamp, and written to its rows.
        if NEAR {
            if is_new {
                cur = read(seen(acc, anchor, before, before, 1.0, decay), r);
                if began < 0 {
                    for &at in rows_at.pending {
                        out[at * n_out + o] = cur;
                    }
                }
                let from = usize::try_from(began).unwrap_or(0);
                for q in from..r {
                    out[rows_at.at(q) * n_out + o] = cur;
                }
                began = r as isize;
            }
        } else if !AFTER {
            if is_new {
                cur = read(seen(acc, anchor, t, before, f, decay), r);
            }
            out[rows_at.at(r) * n_out + o] = cur;
        }
        // The row's own sums, as `push` makes them: a value held over its
        // interval for a mean or a variance, the value itself for a sum, and
        // nothing for a null, which moves neither the sums nor their anchor.
        let own = if NULLS && !usable(xr) {
            Acc::default()
        } else if weighs {
            let m = if NULLS {
                // From the operator's last valued row: the row before, as for
                // every operator that has had a value at each row, where the
                // kernel's mass is the same call's; else its own.
                if r > 0 && lv == steps.tau[r - 1] {
                    steps.m[r]
                } else {
                    let start = if lv.is_nan() { f64::NEG_INFINITY } else { lv };
                    mass_held_to(k, steps.tau[r], start, decay)
                }
            } else if r == 0 {
                steps.m0
            } else {
                steps.m[r]
            };
            Acc::held(xr, m, op.stat.is_var())
        } else {
            Acc {
                s: xr,
                n: 1.0,
                ..Acc::default()
            }
        };
        if NULLS && usable(xr) {
            lv = steps.tau[r];
        }
        if !own.is_empty() {
            let f = if anchor == before {
                f
            } else {
                k.discount_in(t - anchor, decay)
            };
            acc = acc.scaled(f, var).plus(own, var);
            anchor = t;
        } else if acc.is_empty() {
            // Sums of nothing are anchored anywhere: at the row.
            anchor = t;
        }
        if AFTER {
            // Read as the sums stand at the row.
            cur = read(seen(acc, anchor, t, t, 1.0, decay), r);
            out[rows_at.at(r) * n_out + o] = cur;
        }
    }
    acc.write(total, wide);
    *stamp = cur;
    *last_valued = if NULLS { lv } else { steps.tau[x.len() - 1] };
    *anchor_io = anchor;
}

/// A kernel's per-row factors over a block.
#[derive(Clone, Copy)]
struct Steps<'a> {
    /// The kernel's time before the block's first row.
    before: f64,
    tau: &'a [f64],
    f: &'a [f64],
    m: &'a [f64],
    rate: &'a [f64],
    new: &'a [bool],
    /// The first row's mass, which this operator's own last valued row sets.
    m0: f64,
}

/// Where a block's rows are in the held values: the first one's index, and
/// the indices of the rows pending from before.
#[derive(Clone, Copy)]
struct Rows<'a> {
    held_first: u64,
    /// Each row's `seq`.
    seq: &'a [u64],
    pending: &'a [usize],
}

impl Rows<'_> {
    /// The held index of the block's row `r`.
    #[inline(always)]
    fn at(&self, r: usize) -> usize {
        (self.seq[r] - self.held_first) as usize
    }
}

/// Whether a kernel is folded a block at a time by [`fold_op`]: its sums
/// are the running total, with no window to evict from and no sketch to feed.
fn fast_kernel(k: &KernelDef, members: &[usize], ops: &[OpDef]) -> bool {
    k.window_size.is_none()
        && members.iter().all(|&o| {
            !matches!(
                ops[o].stat,
                Stat::Quantile
                    | Stat::Max
                    | Stat::Min
                    | Stat::ExactQuantile
                    | Stat::ExactRank
                    | Stat::PointMean
            )
        })
}

/// Whether a row at `now` is a step forward from `last` within `cap`, or no
/// step: what `push` takes for a plain row on a clock. Always inlined: it
/// runs on every row of a block's scan, where a call (the compiler's choice
/// once `push_plain` grew) cost every plain row about 20 instructions.
#[inline(always)]
fn step_ok(now: ClockValue, last: ClockValue, cap: f64) -> bool {
    match (now, last) {
        (ClockValue::Ns(c), ClockValue::Ns(p)) => {
            c == p || (c > p && !(cap.is_finite() && past_cap(now, last, cap)))
        }
        (ClockValue::F64(c), ClockValue::F64(p)) => {
            let raw = c - p;
            (0.0..=1e308).contains(&raw) && raw <= cap
        }
        // An integer clock's step is the integers' difference, whole, and its
        // cap test is exact (`past_cap`), as `push`'s clocks take it.
        (ClockValue::I64(c), ClockValue::I64(p)) => c == p || (c > p && !past_cap(now, last, cap)),
        _ => false,
    }
}

/// Whether `now` is at or after `last`: no step back.
#[inline]
fn not_before(now: ClockValue, last: ClockValue) -> bool {
    match (now, last) {
        (ClockValue::Ns(c), ClockValue::Ns(p)) => c >= p,
        (ClockValue::F64(c), ClockValue::F64(p)) => (0.0..=1e308).contains(&(c - p)),
        (ClockValue::I64(c), ClockValue::I64(p)) => c >= p,
        _ => false,
    }
}

/// A group's rows of one run, as the fold reads their inputs: each input's
/// values for the group's rows, in row order.
#[derive(Clone, Copy)]
struct Cols<'a> {
    whole: Whole<'a>,
    from: usize,
    len: usize,
}

/// The inputs a run reads: the chunk's own columns, or a group's rows
/// gathered into lists of their own.
#[derive(Clone, Copy)]
enum Whole<'a> {
    Slices(&'a [&'a [f64]]),
    Lists(&'a [Vec<f64>]),
}

impl Cols<'_> {
    #[inline(always)]
    fn x(&self, input: usize) -> &[f64] {
        let whole = match self.whole {
            Whole::Slices(w) => w[input],
            Whole::Lists(w) => w[input].as_slice(),
        };
        &whole[self.from..self.from + self.len]
    }
}

/// What a group's run reads of its rows beside their inputs.
struct Shape {
    len: usize,
    /// Rows that begin a stamp: not the stamp of the row before.
    news: usize,
    /// Where the stamp the run ends in begins, among its rows.
    final_from: usize,
    /// The group's policy time and raw clock before the run.
    g_tau: f64,
    g_off: i64,
    form: OffForm,
    /// The run's last row; `None` on a row-count clock.
    last_now: Option<ClockValue>,
    last_session: Option<u64>,
    /// The run is one row that starts the group's windows over: every
    /// backward kernel takes it through the queue, as `push` does a group's
    /// first row, whatever the kernel.
    first: bool,
}

/// What a run borrows of the core beside the group.
pub(super) struct Parts<'a> {
    pub(super) kernels: &'a [KernelDef],
    pub(super) ops: &'a [OpDef],
    pub(super) members: &'a [Vec<usize>],
    pub(super) held_values: &'a mut VecDeque<f64>,
    pub(super) held_meta: &'a mut VecDeque<Meta>,
    pub(super) held_first: u64,
    pub(super) n_out: usize,
    pub(super) scratch_row: &'a mut Vec<f64>,
    pub(super) scratch_sum: &'a mut Vec<f64>,
    pub(super) n_wait: u32,
    /// Forward kernels: each row of a run waits on them too.
    pub(super) n_forward: u32,
    /// The moments operators' terms: none in the plain loop, which a core
    /// with one never takes.
    pub(super) moments: &'a [MomentsDef],
    /// The profile operators, after the window and the cross operators.
    pub(super) profiles: &'a [super::ProfileDef],
    /// The cross operators' count: a profile's outputs follow theirs.
    pub(super) n_cross: usize,
    /// [`Derived::fast`]: read by the plain loop alone, whose core's
    /// `Derived` is worked out; empty where it is not.
    pub(super) fast: &'a [bool],
}

/// A group a pass over several has met.
#[derive(Debug, Clone)]
struct Touch {
    gi: usize,
    /// The group's last clock, and its session, as far as the pass has read.
    last: ClockValue,
    last_session: Option<u64>,
    /// The raw clock its policy times are measured from.
    origin: ClockValue,
    /// Rows of the pass in the group, and the position of the last.
    count: u32,
    last_row: u32,
    /// Rows pending from before, none or some.
    waiting: bool,
    /// A row-count clock's policy time as the pass has counted it.
    tau: f64,
    /// The group's windows are ended (cut) and its next row starts them over.
    cut: bool,
    /// Rows of the pass that start the group's windows over.
    restarts: u32,
}

/// A row of a pass: its group's place in `touched`, whether it begins a
/// stamp or a stretch, its policy time and its raw clock.
#[derive(Debug, Clone, Copy)]
struct RowRec {
    tau: f64,
    off: i64,
    slot: u32,
    new: bool,
    /// The row starts its group's windows over: the first after a cut, or a
    /// gap past the cap (its policy time is 0).
    restart: bool,
}

/// What a pass over several groups keeps: none of it state.
#[derive(Debug, Clone, Default)]
pub(super) struct Multi {
    /// Per group, whether the pass has met it (`mark == epoch`) and its place
    /// in `touched`.
    epoch: u32,
    mark: Vec<u32>,
    slot: Vec<u32>,
    touched: Vec<Touch>,
    /// Per row of the pass.
    rows: Vec<RowRec>,
    /// The pass's rows by group: positions in the pass, group after group.
    order: Vec<u32>,
    starts: Vec<u32>,
    /// The inputs of the group being run.
    xg: Vec<Vec<f64>>,
    fill: Vec<u32>,
}

impl Multi {
    fn begin(&mut self, groups: usize) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.mark.iter_mut().for_each(|m| *m = 0);
            self.epoch = 1;
        }
        if self.mark.len() < groups {
            self.mark.resize(groups, 0);
            self.slot.resize(groups, 0);
        }
        self.touched.clear();
        self.rows.clear();
    }
}

impl Windows {
    /// Switch the plain loop off or on again: for a test that holds it to
    /// `push`, and a timing of what it saves. Not state.
    #[doc(hidden)]
    pub fn set_plain_run(&mut self, on: bool) {
        self.scratch();
        self.derived.off = !on
            || !self.moments.is_empty()
            || !self.profiles.is_empty()
            || !self.seasonals.is_empty();
    }

    /// Rows the plain loop has taken: for a test to see that it ran.
    #[doc(hidden)]
    pub fn plain_rows(&self) -> u64 {
        self.derived.taken
    }

    /// Bytes the plain loop's buffers hold: what the loop costs in memory.
    #[doc(hidden)]
    pub fn plain_scratch_bytes(&self) -> usize {
        let d = &self.derived;
        let b = &d.bufs;
        let m = &d.multi;
        let f = std::mem::size_of::<f64>();
        (b.tau.capacity() + b.f.capacity() + b.m.capacity() + b.rate.capacity() + b.off.capacity())
            * f
            + b.new.capacity()
            + b.seq.capacity() * 8
            + b.pending.capacity() * std::mem::size_of::<usize>()
            + m.rows.capacity() * std::mem::size_of::<RowRec>()
            + (m.order.capacity()
                + m.starts.capacity()
                + m.fill.capacity()
                + m.mark.capacity()
                + m.slot.capacity())
                * 4
            + m.touched.capacity() * std::mem::size_of::<Touch>()
            + m.xg.iter().map(|v| v.capacity() * f).sum::<usize>()
    }

    /// Whether [`Windows::push_plain`] could take a row now: a plain core
    /// (or one not yet worked out) with the plain loop on. A caller asks this
    /// before it builds the rows.
    #[inline]
    pub(crate) fn plain_may_run(&self) -> bool {
        self.cross.is_none()
            && (!self.derived.ready || !(self.derived.off || self.derived.push_only))
    }

    /// Take as many of `rows`, from its start, as the plain loop runs: each a
    /// step forward in time within the cap and its session, in a core whose
    /// kernels look back, every input of it usable. Returns how many; the
    /// rest is for [`Windows::push`], and so is the first row of a stream, of
    /// a group, and any row after a cut. The state after the rows is the
    /// state `push` would have left.
    pub(crate) fn push_plain(&mut self, rows: &PlainRows<'_>) -> usize {
        self.scratch();
        // The cross-group operators read every row's stamp in `push`.
        if self.derived.off || self.derived.push_only || self.cross.is_some() {
            return 0;
        }
        let several = self.groups.len() > 1 && rows.keys.is_some();
        let mut done = 0;
        while rows.start + done < rows.len {
            let at = rows.start + done;
            let got = match (rows.clock.is_some(), several) {
                (true, true) => self.plain_pass(rows, at),
                (true, false) => self.plain_block(rows, at),
                (false, true) => self.count_pass(rows, at),
                (false, false) => self.count_block(rows, at),
            };
            done += got;
            if got < if several { PASS } else { BLOCK } {
                break;
            }
        }
        self.derived.taken += done as u64;
        done
    }

    /// One block of up to [`BLOCK`] plain rows from `at`, in the one group.
    fn plain_block(&mut self, rows: &PlainRows<'_>, at: usize) -> usize {
        let Some(clock) = rows.clock else { return 0 };
        if self.groups.len() != 1 || rows.group != 0 {
            return 0;
        }
        // The group is the first row's: a later block begins where its key may
        // be another's.
        if rows.keys.is_some_and(|k| k.code(at) != k.code(rows.start)) {
            return 0;
        }
        let n_rows = (rows.len - at).min(BLOCK);
        let cap = self.clock_cfg.gap_cap;
        let grouped = self.grouped;
        let n_wait = self.derived.n_wait;
        // Where the stream stands: the last row's clock, the stretch's origin,
        // and the group's own state, which a plain row continues.
        let (prev, origin, g_tau, g_off, form, prev_session) = {
            let g = &self.groups[0];
            let (Some(prev), Some(origin)) = (g.stamp, g.origin) else {
                return 0;
            };
            if g.restart
                || !g.linked
                || g.last_raw != Some(prev)
                || g.clock.last_clock() != Some(prev)
                || self.shared.last_clock() != Some(prev)
                || (n_wait > 0) == g.pending.is_empty()
                || !(grouped || self.shared.prev_session() == g.clock.prev_session())
                || !self.queues_at_rest(g)
            {
                return 0;
            }
            (prev, origin, g.tau, g.off, g.form, g.clock.prev_session())
        };

        // The block's rows: one pass over the clock and the sessions.
        let mut bufs = std::mem::take(&mut self.derived.bufs);
        bufs.tau.clear();
        bufs.new.clear();
        bufs.off.clear();
        let mut last = prev;
        let mut last_session = prev_session;
        let mut news = 0usize;
        for j in 0..n_rows {
            let now = clock[at + j];
            // A step forward within the cap, or no step: the same stamp.
            let step_ok = step_ok(now, last, cap);
            let session = rows.session.map(|s| s[at + j]);
            let session_ok = match (session, last_session) {
                (Some(s), Some(q)) => s == q,
                _ => true,
            };
            let keys_ok = rows.keys.is_none_or(|k| k.code(at + j) == k.code(at));
            // A policy time past the largest double ends the block: the row
            // goes to `push`, which refuses it (review 2026-11-23, WIN-9).
            let tau = elapsed(now, origin);
            if !(step_ok && session_ok && keys_ok && tau.is_finite()) {
                break;
            }
            let new = now != last;
            news += usize::from(new);
            bufs.new.push(new);
            bufs.tau.push(tau);
            bufs.off.push(offset_of(now));
            last = now;
            last_session = session;
        }
        let len = bufs.tau.len();
        if len == 0 {
            self.derived.bufs = bufs;
            return 0;
        }
        // The stamp the block ends in begins at its last new stamp, or runs
        // on from the rows pending before it.
        let final_from = if news == 0 {
            0
        } else {
            bufs.new.iter().rposition(|&n| n).unwrap_or(0)
        };
        let last_now = clock[at + len - 1];
        self.run_block(
            rows,
            at,
            bufs,
            Shape {
                len,
                news,
                final_from,
                g_tau,
                g_off,
                form,
                last_now: Some(last_now),
                last_session: rows.session.map(|s| s[at + len - 1]),
                first: false,
            },
        );
        len
    }

    /// The block [`Windows::plain_block`] or [`Windows::count_block`] found,
    /// its `bufs` filled with the rows' policy times, new-stamp flags and raw
    /// clocks: run through the group's kernels, and the stream put where the
    /// block's last row leaves it.
    #[inline(always)]
    fn run_block(&mut self, rows: &PlainRows<'_>, at: usize, mut bufs: Bufs, shape: Shape) {
        let Shape {
            len,
            final_from,
            last_now,
            last_session,
            ..
        } = shape;
        let count = last_now.is_none();
        let grouped = self.grouped;
        let n_wait = self.derived.n_wait;
        let Windows {
            kernels,
            ops,
            members,
            groups,
            held_values,
            held_meta,
            held_first,
            n_outputs,
            next_seq,
            scratch_row,
            scratch_sum,
            n_forward,
            derived,
            ..
        } = &mut *self;
        if kernels.is_empty() {
            // Clock-only core (row operators alone): no kernels to fold and no
            // outputs to write; update the group to the block's last row.
            debug_assert_eq!(*n_outputs, 0);
            debug_assert_eq!(*n_forward, 0);
            debug_assert_eq!(n_wait, 0);
            if rows.accepts.is_empty() {
                held_meta.extend(std::iter::repeat_n(
                    Meta {
                        open: 0,
                        accept: true,
                        drop: false,
                    },
                    len,
                ));
            } else {
                // One reserve and a write a row, where a `push_back` a row
                // was a call a row once the compiler stopped inlining it.
                held_meta.extend((0..len).map(|r| Meta {
                    open: 0,
                    accept: rows.accepts.iter().all(|c| usable(c[at + r])),
                    drop: false,
                }));
            }
            let g = &mut groups[0];
            g.tau = bufs.tau[len - 1];
            match last_now {
                Some(last_now) => {
                    (g.off, g.form) = match last_now {
                        ClockValue::Ns(c) => (c, OffForm::Ns),
                        ClockValue::I64(c) => (c, OffForm::Int),
                        ClockValue::F64(c) => (c.to_bits() as i64, OffForm::Bits),
                    };
                    g.stamp = Some(last_now);
                    g.last_raw = Some(last_now);
                }
                None => (g.off, g.form) = (bufs.off[len - 1], OffForm::Bits),
            }
            g.clock.take_plain_run(last_now, last_session);
            self.shared
                .take_plain_run(last_now, if grouped { None } else { last_session });
            self.next_seq += len as u64;
            self.derived.bufs = bufs;
            if !count {
                self.link_back(0);
            }
            self.advance_ready();
            return;
        }
        let seq0 = *next_seq;
        bufs.seq.clear();
        bufs.seq.extend((0..len).map(|r| seq0 + r as u64));
        // One push each for the few values of a short block: `extend` is a call
        // to a fill routine.
        if len * *n_outputs <= 8 {
            for _ in 0..len * *n_outputs {
                held_values.push_back(f64::NAN);
            }
        } else {
            held_values.extend(std::iter::repeat_n(f64::NAN, len * *n_outputs));
        }
        // A row of a row-count clock waits for nothing: its backward
        // windows are read as it joins. One reserve and a write a row, where
        // a `push_back` a row was a call a row once the compiler stopped
        // inlining it.
        let n_forward_rows = *n_forward;
        held_meta.extend((0..len).map(|r| {
            let waits = !count && r >= final_from;
            Meta {
                open: n_forward_rows + if waits { n_wait } else { 0 },
                accept: rows.accepts.iter().all(|c| usable(c[at + r])),
                drop: false,
            }
        }));
        let mut parts = Parts {
            kernels: kernels.as_slice(),
            ops: ops.as_slice(),
            members: members.as_slice(),
            held_values,
            held_meta,
            held_first: *held_first,
            n_out: *n_outputs,
            scratch_row,
            scratch_sum,
            n_wait,
            n_forward: *n_forward,
            moments: &[],
            profiles: &[],
            n_cross: 0,
            fast: derived.fast.as_slice(),
        };
        let cols = Cols {
            whole: Whole::Slices(rows.values),
            from: at,
            len,
        };
        run_group(&mut parts, &mut groups[0], cols, &mut bufs, &shape);

        // The stream where the last row leaves it.
        self.shared
            .take_plain_run(last_now, if grouped { None } else { last_session });
        self.next_seq += len as u64;
        self.derived.bufs = bufs;
        if !count {
            self.link_back(0);
        }
        self.advance_ready();
    }

    /// Whether the core can take rows of a row-count clock: it has read a row,
    /// and a step of 1 is within the cap, so no row of the clock is a capped
    /// one.
    fn count_ready(&self) -> bool {
        self.shared.started() && self.clock_cfg.gap_cap >= 1.0
    }

    /// Whether group `g` is at rest on a row-count clock: it has a row, its
    /// windows are not cut, and every fast kernel stands at its last row.
    fn count_at_rest(&self, g: &Group) -> bool {
        !g.restart
            && g.clock.started()
            && g.pending.is_empty()
            && (self.grouped || self.shared.prev_session() == g.clock.prev_session())
            && self.queues_at_rest(g)
    }

    /// [`Windows::plain_block`] for a row-count clock (the chunk has no clock
    /// column): every row is a stamp of its own, a step of 1 from the row
    /// before, and its policy time the group's plus 1, added row by row as
    /// `push` adds it. A backward window that waits for the next stamp is read
    /// as its row joins, the end of `push` for such a row.
    fn count_block(&mut self, rows: &PlainRows<'_>, at: usize) -> usize {
        if rows.clock.is_some() || self.groups.len() != 1 || rows.group != 0 {
            return 0;
        }
        if rows.keys.is_some_and(|k| k.code(at) != k.code(rows.start)) {
            return 0;
        }
        if !self.count_ready() || !self.count_at_rest(&self.groups[0]) {
            return 0;
        }
        let n_rows = (rows.len - at).min(BLOCK);
        let (g_tau, g_off, form, prev_session) = {
            let g = &self.groups[0];
            (g.tau, g.off, g.form, g.clock.prev_session())
        };
        let mut bufs = std::mem::take(&mut self.derived.bufs);
        bufs.tau.clear();
        bufs.new.clear();
        bufs.off.clear();
        let mut tau = g_tau;
        let mut last_session = prev_session;
        for j in 0..n_rows {
            let session = rows.session.map(|s| s[at + j]);
            let session_ok = match (session, last_session) {
                (Some(s), Some(q)) => s == q,
                _ => true,
            };
            let keys_ok = rows.keys.is_none_or(|k| k.code(at + j) == k.code(at));
            if !(session_ok && keys_ok) {
                break;
            }
            tau += 1.0;
            bufs.new.push(true);
            bufs.tau.push(tau);
            bufs.off.push(tau.to_bits() as i64);
            last_session = session;
        }
        let len = bufs.tau.len();
        if len == 0 {
            self.derived.bufs = bufs;
            return 0;
        }
        self.run_block(
            rows,
            at,
            bufs,
            Shape {
                len,
                news: len,
                final_from: len - 1,
                g_tau,
                g_off,
                form,
                last_now: None,
                last_session: rows.session.map(|s| s[at + len - 1]),
                first: false,
            },
        );
        len
    }

    /// [`Windows::plain_pass`] for a row-count clock: rows of any of the
    /// groups that have one, each its group's next, run a group at a time.
    /// Nothing but its own group's rows touches a group here: no silent list,
    /// no stamp that resolves another group's windows.
    fn count_pass(&mut self, rows: &PlainRows<'_>, at: usize) -> usize {
        let Some(keys) = rows.keys else { return 0 };
        if rows.clock.is_some() || !self.grouped || !self.count_ready() {
            return 0;
        }
        let n_rows = (rows.len - at).min(PASS);
        let mut m = std::mem::take(&mut self.derived.multi);
        m.begin(self.groups.len());
        for j in 0..n_rows {
            let pos = at + j;
            let Some(gi) = keys.known(pos) else { break };
            let slot = if m.mark[gi] == m.epoch {
                m.slot[gi] as usize
            } else {
                let g = &self.groups[gi];
                if !self.count_at_rest(g) {
                    break;
                }
                let t = Touch {
                    gi,
                    last: ClockValue::F64(0.0),
                    last_session: g.clock.prev_session(),
                    origin: ClockValue::F64(0.0),
                    count: 0,
                    last_row: 0,
                    waiting: false,
                    tau: g.tau,
                    cut: false,
                    restarts: 0,
                };
                m.mark[gi] = m.epoch;
                m.slot[gi] = m.touched.len() as u32;
                m.touched.push(t);
                m.touched.len() - 1
            };
            let t = &mut m.touched[slot];
            let session = rows.session.map(|s| s[pos]);
            if matches!((session, t.last_session), (Some(s), Some(q)) if s != q) {
                break;
            }
            t.tau += 1.0;
            let tau = t.tau;
            t.last_session = session;
            t.count += 1;
            t.last_row = j as u32;
            m.rows.push(RowRec {
                tau,
                off: tau.to_bits() as i64,
                slot: slot as u32,
                new: true,
                restart: false,
            });
        }
        while m.touched.last().is_some_and(|t| t.count == 0) {
            let t = m.touched.pop().expect("one");
            m.mark[t.gi] = 0;
        }
        let len = m.rows.len();
        if len == 0 {
            self.derived.multi = m;
            return 0;
        }
        self.run_pass(rows, at, len, &mut m);
        self.shared.take_plain_run(None, None);
        self.next_seq += len as u64;
        self.advance_ready();
        self.derived.multi = m;
        len
    }

    /// Whether every fast kernel of the group is at the group's own last row:
    /// what a read at its time reads is the sums as they stand.
    #[inline]
    fn queues_at_rest(&self, g: &Group) -> bool {
        #[cfg(debug_assertions)]
        for (ki, k) in self.kernels.iter().enumerate() {
            assert_eq!(
                self.derived.fast[ki],
                fast_kernel(k, &self.members[ki], &self.ops)
            );
        }
        self.derived
            .fast
            .iter()
            .zip(&g.queues)
            .all(|(&fast, q)| !fast || (q.total_at == g.tau && q.total.len() == q.sum_w() * q.n))
    }

    /// A group of the pass's first row of it, if it can continue a plain run:
    /// what `plain_block` asks of its one group, but for the stream's clock,
    /// which stands wherever the stream's last row left it.
    fn touch(&self, gi: usize, n_wait: u32) -> Option<Touch> {
        let g = &self.groups[gi];
        let (prev, origin) = (g.stamp?, g.origin?);
        if g.last_raw != Some(prev) || g.clock.last_clock() != Some(prev) {
            return None;
        }
        // A group cut is out of the silent list and its next row starts its
        // windows over, whatever its queues hold; one that is not is in the
        // list and stands at its last row.
        if g.restart {
            if g.linked {
                return None;
            }
        } else if !g.linked || !self.queues_at_rest(g) {
            return None;
        }
        Some(Touch {
            gi,
            last: prev,
            last_session: g.clock.prev_session(),
            origin,
            count: 0,
            last_row: 0,
            // A group whose pending rows a later stamp has resolved has none.
            waiting: !g.restart && n_wait > 0 && !g.pending.is_empty(),
            tau: 0.0,
            cut: g.restart,
            restarts: 0,
        })
    }

    /// The rows of a pass over several groups, found and in `m`, taken a group
    /// at a time through the kernels: the part the clock and the row-count
    /// passes share. The stream's end is the caller's.
    #[allow(clippy::too_many_lines)]
    fn run_pass(&mut self, rows: &PlainRows<'_>, at: usize, len: usize, m: &mut Multi) {
        if self.kernels.is_empty() {
            // Clock-only core (row operators alone): no kernels to fold and no
            // outputs to write; update each touched group to its last row in
            // the pass directly without scattering/gathering per group.
            debug_assert_eq!(self.n_outputs, 0);
            debug_assert_eq!(self.n_forward, 0);
            debug_assert_eq!(self.derived.n_wait, 0);
            if rows.accepts.is_empty() {
                self.held_meta.extend(std::iter::repeat_n(
                    Meta {
                        open: 0,
                        accept: true,
                        drop: false,
                    },
                    len,
                ));
            } else {
                self.held_meta.extend((0..len).map(|j| Meta {
                    open: 0,
                    accept: rows.accepts.iter().all(|c| usable(c[at + j])),
                    drop: false,
                }));
            }
            let has_clock = rows.clock.is_some();
            for t in &m.touched {
                let g = &mut self.groups[t.gi];
                let rec = m.rows[t.last_row as usize];
                g.tau = rec.tau;
                g.restart = false;
                if has_clock {
                    g.origin = Some(t.origin);
                    (g.off, g.form) = match t.last {
                        ClockValue::Ns(c) => (c, OffForm::Ns),
                        ClockValue::I64(c) => (c, OffForm::Int),
                        ClockValue::F64(c) => (c.to_bits() as i64, OffForm::Bits),
                    };
                    g.stamp = Some(t.last);
                    g.last_raw = Some(t.last);
                    g.clock.take_plain_run(Some(t.last), t.last_session);
                } else {
                    (g.off, g.form) = (rec.off, OffForm::Bits);
                    g.clock.take_plain_run(None, t.last_session);
                }
            }
            return;
        }
        let n_wait = self.derived.n_wait;
        // The pass's rows by group.
        let touched = m.touched.len();
        m.starts.clear();
        m.starts.resize(touched + 1, 0);
        for r in &m.rows {
            m.starts[r.slot as usize + 1] += 1;
        }
        for k in 0..touched {
            m.starts[k + 1] += m.starts[k];
        }
        m.order.clear();
        m.order.resize(len, 0);
        m.fill.clear();
        m.fill.extend_from_slice(&m.starts);
        for (j, r) in m.rows.iter().enumerate() {
            let f = &mut m.fill[r.slot as usize];
            m.order[*f as usize] = j as u32;
            *f += 1;
        }

        let mut bufs = std::mem::take(&mut self.derived.bufs);
        let Windows {
            kernels,
            ops,
            members,
            groups,
            held_values,
            held_meta,
            held_first,
            n_outputs,
            next_seq,
            scratch_row,
            scratch_sum,
            n_forward,
            derived,
            ..
        } = &mut *self;
        let seq0 = *next_seq;
        held_values.extend(std::iter::repeat_n(f64::NAN, len * *n_outputs));
        let open = *n_forward;
        held_meta.extend((0..len).map(|j| Meta {
            open,
            accept: rows.accepts.iter().all(|c| usable(c[at + j])),
            drop: false,
        }));
        let mut parts = Parts {
            kernels: kernels.as_slice(),
            ops: ops.as_slice(),
            members: members.as_slice(),
            held_values,
            held_meta,
            held_first: *held_first,
            n_out: *n_outputs,
            scratch_row,
            scratch_sum,
            n_wait,
            n_forward: *n_forward,
            moments: &[],
            profiles: &[],
            n_cross: 0,
            fast: derived.fast.as_slice(),
        };
        let n_inputs = rows.values.len();
        let mut xg = std::mem::take(&mut m.xg);
        xg.resize_with(n_inputs, Vec::new);
        let ms = &*m;
        for t_slot in 0..touched {
            let (lo, hi) = (ms.starts[t_slot] as usize, ms.starts[t_slot + 1] as usize);
            let g = &mut groups[ms.touched[t_slot].gi];
            // A group's rows in segments, as the one-group loop takes its
            // blocks: its buffers stay a block's. A row that starts the
            // group's windows over ends the segment before it and is a run of
            // its own: the group's windows are cut where its last row left
            // them (unless they are cut already) and start again there.
            let order = &ms.order[lo..hi];
            if ms.touched[t_slot].restarts == 0 {
                for idx in order.chunks(BLOCK) {
                    run_segment(
                        &mut parts, g, &mut bufs, &mut xg, &ms.rows, idx, rows, at, seq0, false,
                    );
                }
                continue;
            }
            let mut k = 0;
            while k < order.len() {
                let j = order[k] as usize;
                if ms.rows[j].restart {
                    if !g.restart {
                        end_in(&mut parts, g, End::Cut);
                    }
                    let clock = rows.clock.expect("a restart is on a clock column");
                    restart_in(g, Some(clock[at + j]));
                    run_segment(
                        &mut parts,
                        g,
                        &mut bufs,
                        &mut xg,
                        &ms.rows,
                        &order[k..=k],
                        rows,
                        at,
                        seq0,
                        true,
                    );
                    k += 1;
                    continue;
                }
                let run = order[k..]
                    .iter()
                    .position(|&j| ms.rows[j as usize].restart)
                    .unwrap_or(order.len() - k);
                for idx in order[k..k + run].chunks(BLOCK) {
                    run_segment(
                        &mut parts, g, &mut bufs, &mut xg, &ms.rows, idx, rows, at, seq0, false,
                    );
                }
                k += run;
            }
        }
        m.xg = xg;
        self.derived.bufs = bufs;
    }

    /// One pass of up to [`PASS`] plain rows from `at`, in any of the core's
    /// groups: found in row order, then run a group at a time. A group's rows
    /// are its own whatever the other groups' rows between them do, so each
    /// group is taken over all its rows of the pass, and the stream's end is
    /// put as the rows in order would have put it: the groups' places in the
    /// silent list, the windows the new stamps resolve, and the groups whose
    /// silence the last row's clock shows.
    #[allow(clippy::too_many_lines)]
    fn plain_pass(&mut self, rows: &PlainRows<'_>, at: usize) -> usize {
        let Some(keys) = rows.keys else { return 0 };
        if !self.grouped {
            return 0;
        }
        let (Some(first_stream), Some(clock)) = (self.shared.last_clock(), rows.clock) else {
            return 0;
        };
        let n_rows = (rows.len - at).min(PASS);
        let cap = self.clock_cfg.gap_cap;
        let n_wait = self.derived.n_wait;
        let mut m = std::mem::take(&mut self.derived.multi);
        m.begin(self.groups.len());

        // The rows: one pass over the clock, the sessions and the keys.
        let mut stream = first_stream;
        for j in 0..n_rows {
            let pos = at + j;
            let Some(gi) = keys.known(pos) else { break };
            let now = clock[pos];
            // The stream steps forward or stays: within the cap it is by the
            // group's own step below, the group's last row being at or before
            // the stream's.
            if !not_before(now, stream) {
                break;
            }
            let slot = if m.mark[gi] == m.epoch {
                m.slot[gi] as usize
            } else {
                let Some(t) = self.touch(gi, n_wait) else {
                    break;
                };
                m.mark[gi] = m.epoch;
                m.slot[gi] = m.touched.len() as u32;
                m.touched.push(t);
                m.touched.len() - 1
            };
            let t = &mut m.touched[slot];
            let session = rows.session.map(|s| s[pos]);
            let new = now != t.last;
            if matches!((session, t.last_session), (Some(s), Some(q)) if s != q) {
                break;
            }
            // A row that starts its group's windows over: the first after a
            // cut, or a step forward past the cap -- the stream's own step
            // within it, or the cap would end every group's windows.
            let ok = step_ok(now, t.last, cap);
            let restart = if t.cut {
                not_before(now, t.last)
            } else {
                !ok && cap.is_finite() && not_before(now, t.last)
            };
            if restart {
                if !step_ok(now, stream, cap) {
                    break;
                }
                m.rows.push(RowRec {
                    tau: 0.0,
                    off: offset_of(now),
                    slot: slot as u32,
                    new: true,
                    restart: true,
                });
                t.origin = now;
                t.cut = false;
                t.restarts += 1;
            } else {
                // A group whose pending rows a later stamp resolved does not
                // begin on a tie of its own stamp.
                let tau = elapsed(now, t.origin);
                // Past the largest double, as the block above (WIN-9).
                if !ok || (t.count == 0 && !new && n_wait > 0 && !t.waiting) || !tau.is_finite() {
                    break;
                }
                m.rows.push(RowRec {
                    tau,
                    off: offset_of(now),
                    slot: slot as u32,
                    new,
                    restart: false,
                });
            }
            t.last = now;
            t.last_session = session;
            t.count += 1;
            t.last_row = j as u32;
            stream = now;
        }
        // A group met by the row that stopped the pass has none in it.
        while m.touched.last().is_some_and(|t| t.count == 0) {
            let t = m.touched.pop().expect("one");
            m.mark[t.gi] = 0;
        }
        let len = m.rows.len();
        if len == 0 {
            self.derived.multi = m;
            return 0;
        }

        // The groups whose rows were pending at the stream's stamp and are
        // not in the pass: a later stamp resolves them, where they stand.
        let last_now = clock[at + len - 1];
        if n_wait > 0 && is_after(last_now, first_stream) {
            let mut at_tail = self.tail;
            while let Some(gi) = at_tail {
                if self.groups[gi].pending.is_empty() {
                    break;
                }
                at_tail = self.groups[gi].prev_link;
                if m.mark[gi] != m.epoch {
                    self.flush_group(gi);
                }
            }
        }

        self.run_pass(rows, at, len, &mut m);

        // The stream, and the groups' ends: the rows' last clock, the groups
        // that stamp left behind resolved, the silent list as the rows in order
        // leave it, the groups the clock shows silent.
        self.shared.take_plain_run(Some(last_now), None);
        self.next_seq += len as u64;
        if n_wait > 0 {
            for t in &m.touched {
                if is_after(
                    last_now,
                    self.groups[t.gi].stamp.expect("a group with a row"),
                ) {
                    self.flush_group(t.gi);
                }
            }
        }
        // The groups' places in the silent list: each group goes to the tail
        // at its last row, in the order of the rows.
        for (j, r) in m.rows.iter().enumerate() {
            let t = &m.touched[r.slot as usize];
            if t.last_row as usize == j {
                self.link_back(t.gi);
            }
        }
        self.end_silent(last_now);
        self.advance_ready();
        self.derived.multi = m;
        len
    }
}

/// The raw clock a window's edge is decided from.
#[inline]
fn offset_of(now: ClockValue) -> i64 {
    match now {
        ClockValue::Ns(c) | ClockValue::I64(c) => c,
        ClockValue::F64(c) => c.to_bits() as i64,
    }
}

/// One segment of a group's rows in a pass: `idx` are positions in the pass,
/// in the group's order, run through the group's kernels as one run. `first`:
/// the run is a single row that starts the group's windows over (the caller
/// has restarted the group).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run_segment(
    parts: &mut Parts<'_>,
    g: &mut Group,
    bufs: &mut Bufs,
    xg: &mut [Vec<f64>],
    recs: &[RowRec],
    idx: &[u32],
    rows: &PlainRows<'_>,
    at: usize,
    seq0: u64,
    first: bool,
) {
    let len_g = idx.len();
    bufs.tau.clear();
    bufs.new.clear();
    bufs.off.clear();
    bufs.seq.clear();
    bufs.tau.extend(idx.iter().map(|&j| recs[j as usize].tau));
    bufs.new.extend(idx.iter().map(|&j| recs[j as usize].new));
    bufs.off.extend(idx.iter().map(|&j| recs[j as usize].off));
    bufs.seq.extend(idx.iter().map(|&j| seq0 + u64::from(j)));
    let news = bufs.new.iter().filter(|&&n| n).count();
    for (i, col) in xg.iter_mut().enumerate() {
        col.clear();
        col.extend(idx.iter().map(|&j| rows.values[i][at + j as usize]));
    }
    let final_from = if news == 0 {
        0
    } else {
        bufs.new.iter().rposition(|&n| n).unwrap_or(0)
    };
    let count = rows.clock.is_none();
    // The rows of the stamp the group's run ends in wait for the next.
    if parts.n_wait > 0 && !count {
        for r in final_from..len_g {
            parts.held_meta[(bufs.seq[r] - parts.held_first) as usize].open += parts.n_wait;
        }
    }
    let last = idx[len_g - 1] as usize;
    let shape = Shape {
        len: len_g,
        news,
        final_from,
        g_tau: g.tau,
        g_off: g.off,
        form: g.form,
        last_now: rows.clock.map(|c| c[at + last]),
        last_session: rows.session.map(|s| s[at + last]),
        first,
    };
    let cols = Cols {
        whole: Whole::Lists(xg),
        from: 0,
        len: len_g,
    };
    run_group(parts, g, cols, bufs, &shape);
}

/// A group's run of rows through its forward kernels: the rows wait first, all of
/// them, and then each kernel is taken over the run a row at a time by
/// [`forward_step`], the function `push` calls (see [`run_group`]).
#[inline(never)]
fn run_forward(
    p: &mut Parts<'_>,
    g: &mut Group,
    cols: Cols<'_>,
    bufs: &Bufs,
    form: OffForm,
    len: usize,
) {
    let (n_out, held_first) = (p.n_out, p.held_first);
    for r in 0..len {
        g.waiting.push_back(Wait {
            seq: bufs.seq[r],
            tau: bufs.tau[r],
            off: bufs.off[r],
        });
    }
    let mut held = Held {
        first: held_first,
        n_outputs: n_out,
        values: &mut *p.held_values,
        meta: &mut *p.held_meta,
    };
    for (ki, k) in p.kernels.iter().enumerate() {
        if k.direction != Direction::Forward {
            continue;
        }
        let m = &p.members[ki];
        if m.len() == 1
            && !g.queues[ki].wide()
            && p.ops[m[0]].stat == Stat::Mean
            && g.queues[ki].point.is_empty()
            && g.queues[ki].ext.is_empty()
            && g.queues[ki].ord.is_empty()
            && g.queues[ki].quant.is_empty()
        {
            run_forward_one_narrow(
                k,
                &p.ops[m[0]],
                m[0],
                ki,
                g,
                p.scratch_sum,
                cols.x(p.ops[m[0]].input),
                bufs,
                form,
                len,
                &mut held,
            );
            continue;
        }
        for r in 0..len {
            forward_step(
                k,
                p.ops,
                m,
                ki,
                g,
                p.scratch_row,
                p.scratch_sum,
                FwdRow {
                    seq: bufs.seq[r],
                    tau: bufs.tau[r],
                    off: bufs.off[r],
                    form,
                },
                |input| cols.x(input)[r],
                &mut held,
            );
        }
    }
    retire(p.kernels, g);
}

/// Specialized plain-block forward loop for a single-operator narrow
/// `Stat::Mean` kernel with no side structures (extrema, quantiles, exact
/// order, point-mean), bit-identical to [`forward_step`] + [`close`] +
/// [`fill_forward`] + [`Queue::push`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_forward_one_narrow(
    k: &KernelDef,
    op: &OpDef,
    o: usize,
    ki: usize,
    g: &mut Group,
    scratch_sum: &mut [f64],
    x_in: &[f64],
    bufs: &Bufs,
    form: OffForm,
    len: usize,
    held: &mut Held<'_>,
) {
    let w = k.window_size.expect("a forward kernel has a window");
    let near_in = k.closed.near(Direction::Forward);
    let far_in = k.closed.far(Direction::Forward);
    let min_samples = f64::from(op.min_samples);
    let q = &mut g.queues[ki];
    let mut open = g.open[ki];
    let mut open_x = g.open_x[ki][0];
    let mut open_held = g.open_held[ki][0];
    let mut held_v = g.held[o];
    let mut closed = g.closed[ki];
    let waiting = &g.waiting;
    let held_first = held.first;
    let n_out = held.n_outputs;
    for (r, &xv) in x_in.iter().enumerate().take(len) {
        let (seq, tau, off) = (bufs.seq[r], bufs.tau[r], bufs.off[r]);
        while closed < waiting.len() && {
            let t = waiting[closed];
            let d = gap(form, t.off, off).cmp_window(k);
            if far_in {
                d == Ordering::Greater
            } else {
                d != Ordering::Less
            }
        } {
            let t = waiting[closed];
            closed += 1;
            q.evict::<false>(k, &[], &[], scratch_sum, |_, _, j_off| {
                let ahead = gap(form, t.off, j_off).cmp_zero();
                if near_in {
                    ahead == Ordering::Less
                } else {
                    ahead != Ordering::Greater
                }
            });
            let hr = usize::try_from(t.seq - held_first).expect("a waiting row is held");
            let meta = &mut held.meta[hr];
            meta.open -= 1;
            if meta.accept {
                let far = t.tau + w;
                let mut open_on_edge = false;
                let open_in = open.filter(|&(_, _, o_off)| {
                    let ahead = gap(form, t.off, o_off);
                    let (near, far_cmp) = (ahead.cmp_zero(), ahead.cmp_window(k));
                    open_on_edge = far_cmp == Ordering::Equal;
                    (if near_in {
                        near != Ordering::Less
                    } else {
                        near == Ordering::Greater
                    }) && (if far_in {
                        far_cmp != Ordering::Greater
                    } else {
                        far_cmp == Ordering::Less
                    })
                });
                let seg = q.sum_op::<false>(k, 0);
                let first_own = q
                    .find_oldest(0, |st, i| st.own::<false>(i, 0).n > 0.0)
                    .map(|(p, _, _)| p);
                let base = match first_own {
                    None => None,
                    Some(0) => seg,
                    Some(p) => q.sum_after_op::<false>(k, p - 1, 0),
                };
                let (mut a, mean_at) = match base {
                    Some((b, at)) => (b, Some(at)),
                    None => (Acc::default(), None),
                };
                let mut any = seg.is_some();
                if let Some((_, otau, _)) = open_in {
                    let own = !open_x.is_nan();
                    if !open_held.is_nan() && (own || first_own.is_some()) {
                        let m = if open_on_edge {
                            0.0
                        } else {
                            let from = mean_at.unwrap_or(otau);
                            mass_between_close(k, &mut q.decay, t.tau, from, otau, tau.min(far))
                        };
                        a = a.plus(
                            Acc {
                                s: m * open_held,
                                w: m,
                                n: f64::from(u8::from(own)),
                                ..Acc::default()
                            },
                            false,
                        );
                        any = true;
                    }
                }
                held.values[hr * n_out + o] = if !any || a.n < min_samples || a.w <= 0.0 {
                    f64::NAN
                } else {
                    a.s / a.w
                };
            }
        }
        if let Some((oseq, otau, ooff)) = open.take() {
            let n = f64::from(u8::from(!open_x.is_nan()));
            let acc = if !open_held.is_nan() {
                let mass = mass_between_fill(k, &mut q.decay, otau, otau, tau);
                Acc {
                    s: mass * open_held,
                    w: mass,
                    n,
                    ..Acc::default()
                }
            } else {
                Acc::default()
            };
            q.push_one_narrow(k, oseq, otau, ooff, tau, otau, open_held, acc);
        }
        let v = if usable(xv) { xv } else { f64::NAN };
        open_x = v;
        if !v.is_nan() {
            held_v = v;
        }
        open_held = held_v;
        open = Some((seq, tau, off));
    }
    g.open[ki] = open;
    g.open_x[ki][0] = open_x;
    g.open_held[ki][0] = open_held;
    g.held[o] = held_v;
    g.closed[ki] = closed;
}

/// One group's run of rows, in their own order: the windows the rows resolve
/// are written, every kernel is taken over the whole run, and the group is left
/// as `push` would leave it. The caller has made the rows' places in the held
/// Specialized hot path for a single-operator narrow windowed backward kernel
/// (`ewm_sum`, `ewm_mean`, `ewm_rate`) with `near && !count && !first` and no
/// point/extrema/ord/quantile side structures.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_group_queue_one_narrow(
    p: &mut Parts<'_>,
    g: &mut Group,
    ki: usize,
    k: &KernelDef,
    o: usize,
    cols: Cols<'_>,
    bufs: &Bufs,
    len: usize,
    g_tau: f64,
    g_off: i64,
    form: OffForm,
    n_out: usize,
    held_first: u64,
) {
    let op = &p.ops[o];
    let win = k.window_size.expect("windowed kernel");
    let far = k.closed.far(Direction::Backward);
    let weighs_held = op.stat.weighs_held();
    let partial_drop = op.partial == Partial::Drop;
    let partial_keep = op.partial == Partial::Keep;
    let x_col = cols.x(op.input);
    let q = &mut g.queues[ki];
    let mut last_valued = g.last_valued[o];
    let mut began: isize = -1;
    let mut last_val = g.stamp_values[ki][0];
    for (r, &raw_x) in x_col.iter().enumerate().take(len) {
        let (tau, off, new) = (bufs.tau[r], bufs.off[r], bufs.new[r]);
        let seq = bufs.seq[r];
        if new {
            let (ptau, poff) = if r == 0 {
                (g_tau, g_off)
            } else {
                (bufs.tau[r - 1], bufs.off[r - 1])
            };
            q.evict::<false>(k, &[], &[], p.scratch_sum, |_, _, t_off| {
                let age = gap(form, t_off, poff).cmp_window(k);
                if far {
                    age == Ordering::Greater
                } else {
                    age != Ordering::Less
                }
            });
            let span = win.min(ptau);
            let edge = ptau - win;
            last_val = match q.sum_op::<false>(k, 0) {
                None => empty_value(op),
                Some((sum, at)) => {
                    let a = if weighs_held {
                        let cut = q
                            .find_oldest(0, |st, i| !st.x::<false>(i, 0).is_nan())
                            .map(|(pos, in_front, i)| {
                                let st = q.stack(in_front);
                                let on_edge =
                                    gap(form, st.off[i], poff).cmp_window(k) == Ordering::Equal;
                                (
                                    pos,
                                    st.start::<false>(i, 0),
                                    st.end[i],
                                    st.x::<false>(i, 0),
                                    on_edge,
                                )
                            })
                            .filter(|&(_, start, _, _, on_edge)| on_edge || start < edge);
                        // A mean is read where its sums are anchored, as
                        // `read_backward` reads it.
                        match cut {
                            Some((pos, start, end, x, on_edge)) => {
                                let (mut a, from) = q
                                    .sum_after_op::<false>(k, pos, 0)
                                    .unwrap_or((Acc::default(), end));
                                let m = if on_edge {
                                    0.0
                                } else {
                                    mass_between_in(k, &mut q.decay, from, start.max(edge), end)
                                };
                                a = a.plus(Acc::held(x, m, false), false);
                                a
                            }
                            None => sum,
                        }
                    } else {
                        sum.scaled(k.discount_in(ptau - at, &mut q.decay), false)
                    };
                    value_of(k, op, a, span)
                }
            };
            let complete = ptau >= win;
            let write_val = complete || partial_keep;
            let mark_drop = !complete && partial_drop;
            if began < 0 {
                for &waiting in g.pending.iter() {
                    let hr = usize::try_from(waiting - held_first).expect("a row is held");
                    if mark_drop {
                        p.held_meta[hr].drop = true;
                    }
                    if write_val {
                        p.held_values[hr * n_out + o] = last_val;
                    }
                }
                for &queued in &bufs.seq[..r] {
                    let hr = usize::try_from(queued - held_first).expect("a row is held");
                    if mark_drop {
                        p.held_meta[hr].drop = true;
                    }
                    if write_val {
                        p.held_values[hr * n_out + o] = last_val;
                    }
                }
            } else {
                for &queued in &bufs.seq[began as usize..r] {
                    let hr = usize::try_from(queued - held_first).expect("a row is held");
                    if mark_drop {
                        p.held_meta[hr].drop = true;
                    }
                    if write_val {
                        p.held_values[hr * n_out + o] = last_val;
                    }
                }
            }
            began = r as isize;
        }
        let v = if usable(raw_x) { raw_x } else { f64::NAN };
        let start = if last_valued.is_nan() {
            tau - win
        } else {
            last_valued
        };
        let acc = if v.is_nan() {
            Acc::default()
        } else if weighs_held {
            Acc::held(v, mass_held_to(k, tau, start, &mut q.decay), false)
        } else {
            Acc {
                s: v,
                n: 1.0,
                ..Acc::default()
            }
        };
        if !v.is_nan() {
            last_valued = tau;
        }
        q.push_one_narrow(k, seq, tau, off, tau, start, v, acc);
    }
    g.last_valued[o] = last_valued;
    g.stamp_values[ki][0] = last_val;
}

/// Run one backward queue-based kernel across a plain block, specialized on
/// accumulator width `W` so `wide` is dispatched once per kernel instead of
/// per row.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_group_queue<const W: bool>(
    p: &mut Parts<'_>,
    g: &mut Group,
    ki: usize,
    k: &KernelDef,
    m: &[usize],
    cols: Cols<'_>,
    bufs: &Bufs,
    len: usize,
    g_tau: f64,
    g_off: i64,
    form: OffForm,
    count: bool,
    first: bool,
    near: bool,
    n_out: usize,
    held_first: u64,
) {
    if !W
        && m.len() == 1
        && k.window_size.is_some()
        && near
        && !count
        && !first
        && matches!(p.ops[m[0]].stat, Stat::Sum | Stat::Mean | Stat::Rate)
    {
        let q = &g.queues[ki];
        if q.point.is_empty() && q.ext.is_empty() && q.ord.is_empty() && q.quant.is_empty() {
            run_group_queue_one_narrow(
                p, g, ki, k, m[0], cols, bufs, len, g_tau, g_off, form, n_out, held_first,
            );
            return;
        }
    }
    let q = &mut g.queues[ki];
    let rw = row_w::<W>();
    // Where the stamp the next read is of begins, among the block's
    // rows: -1 for the rows pending from before it.
    let mut began: isize = -1;
    for r in 0..len {
        let (tau, off, new) = (bufs.tau[r], bufs.off[r], bufs.new[r]);
        let seq = bufs.seq[r];
        if new && near && !count && !first {
            // The stamp before this one is complete: its rows are
            // read at its own time.
            let (ptau, poff) = if r == 0 {
                (g_tau, g_off)
            } else {
                (bufs.tau[r - 1], bufs.off[r - 1])
            };
            read_backward::<W>(
                k,
                p.ops,
                m,
                q,
                p.scratch_sum,
                ptau,
                poff,
                form,
                &mut g.stamp_values[ki],
            );
            let complete = k.window_size.is_none_or(|w| ptau >= w);
            let from = usize::try_from(began).unwrap_or(0);
            let nothing: &[u64] = &[];
            let earlier = if began < 0 {
                g.pending.as_slice()
            } else {
                nothing
            };
            let theirs = (from..r).map(|q| bufs.seq[q]);
            for waiting in earlier.iter().copied().chain(theirs) {
                let held = Held {
                    first: held_first,
                    n_outputs: n_out,
                    values: &mut *p.held_values,
                    meta: &mut *p.held_meta,
                };
                write_backward(p.ops, m, waiting, &g.stamp_values[ki], complete, held);
            }
            began = r as isize;
        }
        if new && !near && first {
            // The first row of a stretch reads an empty queue: no value,
            // or the sum of nothing for a sum with no minimum.
            for (j, &o) in m.iter().enumerate() {
                g.stamp_values[ki][j] = empty_value(&p.ops[o]);
            }
        } else if new && !near {
            read_backward::<W>(
                k,
                p.ops,
                m,
                q,
                p.scratch_sum,
                tau,
                off,
                form,
                &mut g.stamp_values[ki],
            );
        }
        // A value is held from the operator's last valued row; the
        // first of a stretch from before it: from `-inf`, or from a
        // window back where one bounds the mass.
        for (j, &o) in m.iter().enumerate() {
            let v = cols.x(p.ops[o].input)[r];
            let v = if usable(v) { v } else { f64::NAN };
            let start = if g.last_valued[o].is_nan() {
                k.window_size.map_or(f64::NEG_INFINITY, |w| tau - w)
            } else {
                g.last_valued[o]
            };
            let stat = p.ops[o].stat;
            let acc = if v.is_nan() {
                Acc::default()
            } else if stat.weighs_held() {
                Acc::held(v, mass_held_to(k, tau, start, &mut q.decay), stat.is_var())
            } else {
                Acc {
                    s: v,
                    n: 1.0,
                    ..Acc::default()
                }
            };
            let b = j * rw;
            p.scratch_row[b] = start;
            p.scratch_row[b + 1] = v;
            acc.write(&mut p.scratch_row[b + 2..], W);
            if !v.is_nan() {
                g.last_valued[o] = tau;
            }
        }
        q.push::<W>(
            k,
            p.ops,
            m,
            seq,
            tau,
            off,
            tau,
            &p.scratch_row[..rw * m.len()],
            p.scratch_sum,
        );
        if near && count {
            // The row's own windows, as `flush_group` reads them at its
            // end.
            read_backward::<W>(
                k,
                p.ops,
                m,
                q,
                p.scratch_sum,
                tau,
                off,
                form,
                &mut g.stamp_values[ki],
            );
        }
        if !near || count {
            let complete = k.window_size.is_none_or(|w| tau >= w);
            let held = Held {
                first: held_first,
                n_outputs: n_out,
                values: &mut *p.held_values,
                meta: &mut *p.held_meta,
            };
            write_backward(p.ops, m, seq, &g.stamp_values[ki], complete, held);
        }
    }
}

/// values and decided that each is a plain step forward in the group.
#[allow(clippy::too_many_lines)]
fn run_group(p: &mut Parts<'_>, g: &mut Group, cols: Cols<'_>, bufs: &mut Bufs, sh: &Shape) {
    let Shape {
        len,
        news,
        final_from,
        g_tau,
        g_off,
        form,
        last_now,
        last_session,
        first,
    } = *sh;
    let n_out = p.n_out;
    let n_wait = p.n_wait;
    let held_first = p.held_first;
    // A row-count clock: every row is a stamp of its own, and a backward
    // window that waits for the next stamp is read as its row joins.
    let count = last_now.is_none();
    // The rows pending from before, as held indices; a new stamp's read goes to
    // them. A kernel without a wait has none.
    let mut pending = std::mem::take(&mut bufs.pending);
    pending.clear();
    pending.extend(
        g.pending
            .iter()
            .map(|&s| usize::try_from(s - held_first).expect("a pending row is held")),
    );
    if news > 0 {
        for &q in &pending {
            p.held_meta[q].open -= 1;
        }
    }
    // A kernel with a window, or a quantile, is the queue's: the same reads,
    // row values and pushes `push` makes, a row at a time, without what
    // `push` decides around them. Each kernel's queue is its own, so a
    // kernel is taken over the whole block before the next.
    for (ki, k) in p.kernels.iter().enumerate() {
        let m = &p.members[ki];
        // The kernel's answer, worked out once: the plain loop's tests run
        // in a debug build, so each of them holds it to the definition.
        debug_assert_eq!(p.fast[ki], fast_kernel(k, m, p.ops));
        if k.direction == Direction::Forward || (!first && p.fast[ki]) {
            continue;
        }
        let q = &mut g.queues[ki];
        let near = k.closed.near(Direction::Backward);
        let wide = q.wide();
        by_width!(
            wide,
            run_group_queue(
                p, g, ki, k, m, cols, bufs, len, g_tau, g_off, form, count, first, near, n_out,
                held_first,
            )
        );
    }
    // A forward kernel is the queue's too: each row closes the windows it
    // reaches past and joins the queue as `push` does it, a row at a time, a
    // kernel over the whole block. The rows wait first, all of them: no row
    // closes a window of its own or a later row's (a window of a width above
    // 0 holds the rows after its row, and a row at the stamp is not past it),
    // and the kernels' queues share nothing.
    if p.n_forward > 0 {
        run_forward(p, g, cols, bufs, form, len);
    }
    let out = p.held_values.make_contiguous();
    let rows_at = Rows {
        held_first,
        seq: &bufs.seq,
        pending: &pending,
    };

    for (ki, k) in p.kernels.iter().enumerate() {
        debug_assert_eq!(p.fast[ki], fast_kernel(k, &p.members[ki], p.ops));
        if first || !p.fast[ki] {
            continue;
        }
        let q = &mut g.queues[ki];
        let (wide, sw) = (q.wide(), q.sum_w());
        let near = k.closed.near(Direction::Backward);
        let has_rate = p.members[ki].iter().any(|&o| p.ops[o].stat == Stat::Rate);
        let needs_mass = p.members[ki].iter().any(|&o| p.ops[o].stat.weighs_held());
        bufs.f.clear();
        bufs.m.clear();
        bufs.rate.clear();
        let mut before = q.total_at;
        for r in 0..len {
            let t = bufs.tau[r];
            bufs.f.push(k.discount_in(t - before, &mut q.decay));
            bufs.m.push(if r == 0 || !needs_mass {
                0.0
            } else {
                mass_held_to(k, t, bufs.tau[r - 1], &mut q.decay)
            });
            if has_rate {
                // The read at this step: the previous stamp's under "right"
                // and "both", the row's own before it joins otherwise.
                let span = match (near && !count, r) {
                    (true, 0) => g_tau,
                    (true, _) => bufs.tau[r - 1],
                    (false, _) => t,
                };
                bufs.rate.push(k.clock_mass(span));
            }
            before = t;
        }
        let ties = news < len;
        bufs.anchor.clear();
        bufs.anchor
            .extend((0..q.n).map(|j| q.total_at_op.get(j).copied().unwrap_or(q.total_at)));
        for (j, &o) in p.members[ki].iter().enumerate() {
            let op = &p.ops[o];
            let var = wide && q.var[j];
            let x = cols.x(op.input);
            let nulls = !x.iter().fold(true, |ok, &v| ok & usable(v));
            // The first row's mass is from the operator's own last valued
            // row, which a null input moved for this operator alone.
            let start = if g.last_valued[o].is_nan() {
                f64::NEG_INFINITY
            } else {
                g.last_valued[o]
            };
            let m0 = if op.stat.weighs_held() && !nulls {
                mass_held_to(k, bufs.tau[0], start, &mut q.decay)
            } else {
                0.0
            };
            let steps = Steps {
                before: q.total_at,
                tau: &bufs.tau,
                f: &bufs.f,
                m: &bufs.m,
                rate: &bufs.rate,
                new: &bufs.new,
                m0,
            };
            macro_rules! fold {
                ($near:literal, $ties:literal, $nulls:literal, $after:literal) => {
                    fold_op::<$near, $ties, $nulls, $after>(
                        k,
                        op,
                        var,
                        wide,
                        &mut q.total[j * sw..],
                        x,
                        steps,
                        &mut q.decay,
                        out,
                        o,
                        n_out,
                        rows_at,
                        &mut g.stamp_values[ki][j],
                        &mut g.last_valued[o],
                        &mut bufs.anchor[j],
                    )
                };
            }
            match (near, ties, nulls, count) {
                (true, false, false, false) => fold!(true, false, false, false),
                (true, false, true, false) => fold!(true, false, true, false),
                (true, true, false, false) => fold!(true, true, false, false),
                (true, true, true, false) => fold!(true, true, true, false),
                (false, false, false, false) => fold!(false, false, false, false),
                (false, false, true, false) => fold!(false, false, true, false),
                (false, true, false, false) => fold!(false, true, false, false),
                (false, true, true, false) => fold!(false, true, true, false),
                // A row-count clock: no stamp repeats, and a window that waits
                // for the next stamp is read after its row joins.
                (true, _, false, true) => fold!(false, false, false, true),
                (true, _, true, true) => fold!(false, false, true, true),
                (false, _, false, true) => fold!(false, false, false, false),
                (false, _, true, true) => fold!(false, false, true, false),
            }
        }
        q.total_at = bufs.tau[len - 1];
        // Each operator's anchor, written only where one is not the newest
        // row's (`Queue::push`).
        q.total_at_op.clear();
        if bufs.anchor.iter().any(|&a| a != q.total_at) {
            q.total_at_op.extend_from_slice(&bufs.anchor);
        }
    }

    // The group where the last row leaves it.
    g.tau = bufs.tau[len - 1];
    match last_now {
        Some(last_now) => {
            (g.off, g.form) = match last_now {
                ClockValue::Ns(c) => (c, OffForm::Ns),
                ClockValue::I64(c) => (c, OffForm::Int),
                ClockValue::F64(c) => (c.to_bits() as i64, OffForm::Bits),
            };
            g.stamp = Some(last_now);
            g.last_raw = Some(last_now);
            if n_wait > 0 {
                if news > 0 {
                    g.pending.clear();
                }
                g.pending.extend((final_from..len).map(|r| bufs.seq[r]));
            }
        }
        // No clock column: the policy time's bits, and no stamp.
        None => (g.off, g.form) = (bufs.off[len - 1], OffForm::Bits),
    }
    g.clock.take_plain_run(last_now, last_session);
    bufs.pending = pending;
}
