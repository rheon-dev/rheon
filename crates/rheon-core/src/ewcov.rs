//! `EwCov`: exponentially weighted first/second moments of a vector stream
//! (docs/PLAN.md §4.7). The shared accumulator behind EW-ridge, RLS and Kalman,
//! and exposed on its own as `rp.spec.ew_cov()`.
//!
//! All statistics are stored as weighted *means* (not sums), which keeps them
//! bounded under arbitrarily long runs (docs/PLAN.md §7), and the second
//! moments are kept **centered** (a weighted Welford update) rather than raw:
//!
//! ```text
//! W'     = lam * W + w
//! a      = lam * W / W'        b = w / W'        (a + b = 1)
//! delta  = x - m
//! m'     = m + b * delta
//! C'_ij  = a * C_ij + a * b * delta_i * delta_j
//! ```
//!
//! Centered updates matter because the earlier raw form derived the variance as
//! `E[x²] − m²`, and that subtraction loses precision when the mean is large
//! relative to the spread: a unit-variance feature around 1e8 has
//! `var/E[x²] ≈ 1e-16`, so the variance was destroyed entirely. With this form
//! the variance is accurate at any offset (see the river
//! cross-check in `tests/test_river.py`). [`EwCov::raw`] reconstructs the
//! raw moment as `C_ij + m_i m_j` for the callers that genuinely need it (the
//! uncentered normal equations).

use crate::Runs;
use crate::since::Since;
use serde::{Deserialize, Serialize};

pub use diag::EwCovDiag;

mod diag;
mod held;
mod lower;
mod merge_bound;
/// The precision prior's scale (the share of the ridge in the normalised
/// co-moments, the prior read as one row at the start that decays as the
/// rows do) for a window of weight `w_window` whose rows have decayed by `f`
/// since its start (the factor the window's snapshot is carried forward
/// by), where the window keeps no record of its first row's weight (a state
/// saved before [`crate::window::FirstRows`], which goes on as it was saved):
/// the prior is a unit row at the window's start, so its weight in sum
/// form is `f` and its share `f / W_R`, what a fresh model fed the window's
/// rows reads at unit weights. A window that keeps the record reads the
/// prior at its first row's weight instead, so a weight's scale moves
/// nothing (review 584, M11-1). The stream's `s·W` over the window's weight
/// kept the whole stream's decay in it, so under a half-life the window's
/// ridge tended to 0 as the stream ran: a windowed `ew_class` of 6 rows at a
/// half-life of 50 read 1.00 after 400 rows where a model of the window's
/// rows reads 0.46 (review 584, M11-1; COV-3 was its no-decay case, rule 5's
/// thirty-second exception). An empty window, a decay unknown (`None`), or a
/// ratio past the doubles keeps `s`.
pub(crate) fn window_precision_scale(s: f64, f: Option<f64>, w_window: f64) -> f64 {
    if let Some(f) = f
        && w_window > 0.0
        && f > 0.0
    {
        let v = f / w_window;
        if v.is_finite() {
            return v;
        }
    }
    s
}

#[cfg(test)]
pub(crate) use merge_bound::SUBNORMALS as MERGE_SUBNORMALS;
mod par;
mod settle;

pub(crate) use held::HeldSteps;
pub use lower::LowerTriangle;
pub(crate) use lower::row_at;

/// Is a centered variance large enough to standardize by, given the raw second
/// moment it was computed from?
///
/// `var = E[x²] − m²` loses precision by cancellation when the mean is large
/// relative to the spread: the absolute error is on the order of
/// `f64::EPSILON * E[x²]`. The threshold is a small multiple of that noise
/// floor, so a genuine variance is kept even when it sits on a large offset
/// (a unit-variance feature around 1e6 has `var/raw ≈ 1e-12`, which is real),
/// while a variance that has actually been destroyed by cancellation is
/// rejected and the feature dropped from the solve.
///
/// A previous fixed `1e-10 * raw` threshold was ~450,000x the noise floor and
/// silently discarded usable features at ordinary financial scales.
///
/// Since [`EwCov`] switched to centered (Welford) updates the variance no
/// longer suffers cancellation, so the only question left is whether the
/// feature is genuinely constant — which gives *exactly* zero, because every
/// deviation from the running mean is exactly zero. The `raw_second_moment`
/// argument is kept for callers and for the doc trail, but is no longer used to
/// scale the threshold: doing so is what silently dropped usable features
/// sitting on a large offset.
#[inline]
pub fn variance_is_usable(var: f64, _raw_second_moment: f64) -> bool {
    var > 0.0 && var.is_finite()
}

/// The co-moments' rank-one step on one thread, `c_ij = a·c_ij + (a·b·d_i)·d_j`
/// over the lower triangle, `j ≤ i`, packed ([`LowerTriangle`]):
/// [`EwCov::update`]'s serial path, the same expression per entry as its
/// threaded one. At 3 to 12 features it runs at a side fixed when compiled
/// ([`rank_one_fixed`]); at 0 to 2 and from 13 up, at a side read at run
/// time ([`rank_one_lower_rows`]). Each entry is the same number either
/// way, so the choice moves no bit of a prediction or a state.
///
/// A lower row is `i + 1` entries long, so at a few features each row of the
/// run-time loop is mostly its vector loop's prologue and tail; at a fixed
/// side every row's length is known and the compiler lays the rows out
/// without either.
/// Measured on arm64 (the loop alone, standalone, 2026-11-09; ns a row,
/// run-time side against fixed): 2.9 against 3.9 at 2, 4.2/4.0 at 3,
/// 5.7/4.2 at 4, 7.4/4.4 at 5, 12.6/5.1 at 7, 13.6/6.0 at 8, 17.3/6.5 at
/// 9, 16.4/7.7 at 10, 21.5/10.1 at 12, and 31.2/29.7 at 16, where the
/// rows are no longer laid out whole. It replaces, on x86-64, whole rows of
/// a square storage below 10 features, upper entries too, which beat the
/// run-time lower rows by up to 1.37 there and which a packed triangle
/// cannot take.
#[inline]
fn rank_one_rows(c: &mut [f64], k: usize, d: &[f64], a: f64, b: f64) {
    match k {
        3 => rank_one_fixed::<3>(c, d, a, b),
        4 => rank_one_fixed::<4>(c, d, a, b),
        5 => rank_one_fixed::<5>(c, d, a, b),
        6 => rank_one_fixed::<6>(c, d, a, b),
        7 => rank_one_fixed::<7>(c, d, a, b),
        8 => rank_one_fixed::<8>(c, d, a, b),
        9 => rank_one_fixed::<9>(c, d, a, b),
        10 => rank_one_fixed::<10>(c, d, a, b),
        11 => rank_one_fixed::<11>(c, d, a, b),
        12 => rank_one_fixed::<12>(c, d, a, b),
        _ => rank_one_lower_rows(c, k, d, a, b),
    }
}

#[cfg(test)]
thread_local! {
    /// The rank-one steps taken on the resolved-deviation path.
    static RESOLVED_STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The kept factor's spares dropped for a factor of another order.
    static SPARE_DROPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The diagonally shrunk reads this thread has taken without a copy.
    static INLINE_SHRUNK_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The precision inverses this thread has solved.
    static PRECISION_INVERSES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The factorizations for a distance and density together.
    static LOGLIK_FACTORS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The factorizations populating [`EwCovModel::mahal_factor`] on `&self` reads.
    static MAHAL_CACHE_FACTORS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// [`rank_one_rows`] row by row over the packed lower triangle. Out of line,
/// so the loop is compiled on its own rather than inside `update` beside the
/// threaded branch, where it ran 21% slower than 0.13.0's identical loop at
/// `k = 20` (task 250).
///
/// Each row is split off the rows left, `i + 1` long, and run beside
/// `d[..=i]`, of its own length: found by its place, a row and `d` whole
/// were two lengths for the loop to reconcile on every row, and each
/// row's place two bounds to check (task 374: 60 instructions a row more
/// than a square's rows at 20 features on arm64, with no statistic read).
struct RankOneLowerLanes<'a> {
    c: &'a mut [f64],
    k: usize,
    d: &'a [f64],
    a: f64,
    ab: f64,
}

impl pulp::WithSimd for RankOneLowerLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) {
        let Self { c, k, d, a, ab } = self;
        let tri = row_at(k);
        assert!(c.len() >= tri && d.len() >= k);
        let mut rows = &mut c[..tri];
        let d = &d[..k];
        let va = simd.splat_f64s(a);
        for (i, &di) in d.iter().enumerate() {
            let ab_di = ab * di;
            let (row, rest) = std::mem::take(&mut rows).split_at_mut(i + 1);
            rows = rest;
            let (cv, ct) = S::as_mut_simd_f64s(row);
            let (dv, dt) = S::as_simd_f64s(&d[..=i]);
            let n = cv.len();
            if n > 0 {
                let dv = &dv[..n];
                let vab_di = simd.splat_f64s(ab_di);
                let (c2, c1) = cv.as_chunks_mut::<2>();
                let (d2, d1) = dv.as_chunks::<2>();
                for (cc, dd) in c2.iter_mut().zip(d2) {
                    cc[0] = simd.add_f64s(simd.mul_f64s(va, cc[0]), simd.mul_f64s(vab_di, dd[0]));
                    cc[1] = simd.add_f64s(simd.mul_f64s(va, cc[1]), simd.mul_f64s(vab_di, dd[1]));
                }
                if let (Some(cc), Some(&dd)) = (c1.first_mut(), d1.first()) {
                    *cc = simd.add_f64s(simd.mul_f64s(va, *cc), simd.mul_f64s(vab_di, dd));
                }
            }
            for (cj, &dj) in ct.iter_mut().zip(dt) {
                *cj = a * *cj + ab_di * dj;
            }
        }
    }
}

#[inline(never)]
fn rank_one_lower_rows(c: &mut [f64], k: usize, d: &[f64], a: f64, b: f64) {
    let ab = a * b;
    if k >= 4 {
        #[cfg(test)]
        LANE_STEPS.with(|n| n.set(n.get() + 1));
        crate::shrink::dispatch_simd(RankOneLowerLanes { c, k, d, a, ab });
        return;
    }
    let mut rows = &mut c[..row_at(k)];
    for (i, &di) in d[..k].iter().enumerate() {
        let ab_di = ab * di;
        let (row, rest) = std::mem::take(&mut rows).split_at_mut(i + 1);
        rows = rest;
        for (cj, &dj) in row.iter_mut().zip(&d[..=i]) {
            *cj = a * *cj + ab_di * dj;
        }
    }
}

/// [`rank_one_lower_rows`] at the side `K`, fixed when compiled
/// ([`rank_one_rows`]). Out of line, as that one.
#[inline(never)]
fn rank_one_fixed<const K: usize>(c: &mut [f64], d: &[f64], a: f64, b: f64) {
    let (d, _) = d
        .split_first_chunk::<K>()
        .expect("a deviation for every feature");
    let (c, _) = c
        .split_at_mut_checked(K * (K + 1) / 2)
        .expect("a lower triangle of the side");
    let mut at = 0;
    for (i, &di) in d.iter().enumerate() {
        let ab_di = a * b * di;
        for (cj, &dj) in c[at..=at + i].iter_mut().zip(d.iter()) {
            *cj = a * *cj + ab_di * dj;
        }
        at += i + 1;
    }
}

/// How [`EwCov::update_by`] takes the co-moments' rank-one step: at once
/// ([`EachRow`], every update but a replay's) or held for a blocked merge
/// ([`HeldSteps`]). A type parameter, so [`EwCov::update`] decides
/// nothing about it per row.
pub(crate) trait CoStep {
    fn rank_one(&mut self, c: &mut [f64], k: usize, d: &[f64], a: f64, b: f64, threads: Threads);
    /// Take every step held into `c`; `true` where any was. Before a row
    /// whose variances take a deviation other than its co-moments do
    /// ([`EwCov::update_by`]), which is then taken at once.
    fn settle(&mut self, _c: &mut [f64], _k: usize) -> bool {
        false
    }
}

#[cfg(test)]
thread_local! {
    /// The rank-one steps this thread has split across threads.
    static PAR_ROWS_TAKEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The rank-one steps this thread has run on the SIMD lanes.
    static LANE_STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The rank-one step taken as the row arrives: on one thread by
/// [`rank_one_rows`], or the same expression per entry with the rows
/// split across threads ([`EwCov::set_threads`]).
pub(crate) struct EachRow;

impl CoStep for EachRow {
    #[inline(always)]
    fn rank_one(&mut self, c: &mut [f64], k: usize, d: &[f64], a: f64, b: f64, threads: Threads) {
        let workers = if threads.0 > 1 && k * k >= par::PAR_MIN_ENTRIES {
            threads.workers()
        } else {
            1
        };
        if workers > 1 {
            #[cfg(test)]
            PAR_ROWS_TAKEN.with(|n| n.set(n.get() + 1));
            par::rows(c, k, workers, |i, row| {
                let ab_di = a * b * d[i];
                for (cj, &dj) in row[..=i].iter_mut().zip(d.iter()) {
                    *cj = a * *cj + ab_di * dj;
                }
            });
        } else {
            rank_one_rows(c, k, d, a, b);
        }
    }
}

/// A reusable row buffer that is not state: two accumulators with the same
/// moments are the same accumulator whatever is left in their scratch, and a
/// state file carries none of it.
#[derive(Debug, Default)]
pub(crate) struct Scratch(pub(crate) Vec<f64>);

/// Its buffer cloned into the destination's ([`crate::clone_fields`]).
impl Clone for Scratch {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }

    fn clone_from(&mut self, source: &Self) {
        self.0.clone_from(&source.0);
    }
}

impl PartialEq for Scratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// How many threads the `k²` work runs on ([`EwCov::set_threads`]):
/// configuration, not state. A state file carries none of it, and two
/// accumulators with the same moments are the same accumulator whatever
/// threads each runs on, so [`PartialEq`] ignores it. One by default.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Threads(usize);

impl Default for Threads {
    fn default() -> Self {
        Self(1)
    }
}

impl Threads {
    /// The threads the `k²` work runs on here: the count set, capped at
    /// the current pool's size.
    fn workers(self) -> usize {
        self.0.min(crate::pieces::degree()).max(1)
    }
}

impl PartialEq for Threads {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Rows waiting for a blocked Gram update.
///
/// `x` is the held rows, row-major `n * k`, with `lam[i]` and `w[i]` the
/// row's decay and weight, in arrival order. Flat rather than one `Vec` per
/// row so that the block is one allocation that keeps its capacity from one
/// flush to the next, and so that the product can read it in place as a
/// matrix. `w_open` is `w_sum` at the moment the block opened; the scalars
/// advance per row, so by flush time `w_sum` is already the post-block weight
/// and the pre-block one has to have been kept.
#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Pending {
    /// `0` means blocking is off, which is every model but `ewridge`.
    block_rows: usize,
    x: Vec<f64>,
    lam: Vec<f64>,
    w: Vec<f64>,
    w_open: f64,
}

crate::clone_fields!(Pending {
    block_rows,
    x,
    lam,
    w,
    w_open
});

impl Pending {
    fn is_off(&self) -> bool {
        self.block_rows == 0 && self.lam.is_empty()
    }

    fn len(&self) -> usize {
        self.lam.len()
    }

    /// Drop the held rows, keeping the capacity for the next block.
    fn clear_rows(&mut self) {
        self.x.clear();
        self.lam.clear();
        self.w.clear();
    }
}

/// A held block as [`EwCov::flush`] has it before its product: each row's
/// deviation from the block's own weighted mean, `a = x − m_B` (row-major
/// `n × k`), each row's weight at the end of the block `u`, the block's mean
/// `m_B` and the residue `δ = Σ uᵢ aᵢ / U` the mean leaves. What an owner
/// that holds more per row than the features -- `ewridge`'s targets
/// ([`crate::gaps`], docs/PLAN.md task 257) -- folds into its own moments
/// from the same pass over the block.
pub(crate) struct Block<'a> {
    pub(crate) a: &'a [f64],
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) u: &'a [f64],
    pub(crate) m_b: &'a [f64],
    pub(crate) delta: &'a [f64],
    /// The threads the owner's own `k`-wide work may run on
    /// ([`EwCov::set_threads`], capped at the pool's).
    pub(crate) threads: usize,
}

/// A merge's between-term weight, `W_A·U/W'²`: the history's and the
/// block's shares of `W'`, multiplied. Formed as the one quotient where
/// `W'²` is a normal double, and as the product of the two shares where it
/// is not -- past `W' ≈ 1.34e154`, where the square overflows, and below
/// `1.5e-154`, where it leaves the normal range, both read `inf/inf` or
/// `0/0` as the quotient (docs/PLAN.md task 269, review round 8 A-2). Every
/// merge whose square is normal keeps the quotient's bits.
#[inline]
pub(crate) fn between_share(w_a: f64, u_sum: f64, w_new: f64) -> f64 {
    let sq = w_new * w_new;
    if sq.is_normal() {
        w_a * u_sum / sq
    } else {
        (w_a / w_new) * (u_sum / w_new)
    }
}

/// What an owner holds beside a blocked accumulator's rows: told of each
/// row the block holds, as it is held, and handed the block when it is
/// merged ([`EwCov::update_riding`], [`EwCov::skip_riding`],
/// [`EwCov::flush_riding`]). `fold(None)` is a block merged with nothing to
/// fold -- no weight among its rows, or rows a damaged state could not
/// trust -- whose held values are dropped.
///
/// The rider is a type parameter, not a trait object, so the accumulator
/// without one -- [`NoRider`], every caller but a blocked `ewridge`'s
/// targets -- compiles to the code it had before riders existed: no check
/// per row, no call, and the merge's two passes in one loop.
pub(crate) trait Rider {
    /// Whether the rider reads the block. `false` only for [`NoRider`], and
    /// a constant, so the branch on it is decided at compile time.
    const RIDES: bool = true;
    fn held(&mut self);
    fn fold(&mut self, block: Option<&Block<'_>>);
}

/// No rider: [`EwCov::update`], [`EwCov::skip`] and [`EwCov::flush`].
pub(crate) struct NoRider;

impl Rider for NoRider {
    const RIDES: bool = false;
    #[inline(always)]
    fn held(&mut self) {}
    #[inline(always)]
    fn fold(&mut self, _: Option<&Block<'_>>) {}
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct EwCov {
    k: usize,
    /// EW sum of weights (the `n_eff` count).
    w_sum: f64,
    /// EW sum of *squared* weights, `Q = Sum w^2` under `lam^2` decay, from
    /// which Kish's effective sample size `W^2 / Q` follows
    /// (docs/ENHANCEMENTS.md E45). `None` in a state written before task 38:
    /// the history behind `w_sum` cannot be replayed, and a `Q` accumulated
    /// from the resume point paired with a `W` from the whole stream reports
    /// an effective size that is wrong by the length of the history. Such a
    /// state keeps reporting `None`, which is the honest answer.
    ///
    /// Written even when `None` (as nil), as every state saved since holds
    /// it. A state is read by name (`crates/rheon-core/tests/state_encoding.rs`),
    /// where a skipped field moves nothing.
    ///
    /// Kept beside a power of two of its own ([`crate::sqsum::KishSum`]):
    /// at weights of `1e-200` every square was 0, and Kish's size absent
    /// for good (review 2026-11-23, REG-12). Written as the plain number
    /// while the power is 0, the bytes of a state before it.
    #[serde(default)]
    q_sum: crate::sqsum::KishSum,
    /// Product of all decay factors applied so far (a decaying prior's scale).
    prior_scale: f64,
    /// EW mean vector, length `k`.
    m: Vec<f64>,
    /// EW **centered** co-moments, `k*k`, kept as their lower triangle,
    /// packed: symmetric by construction, and written whole, mirrored, to
    /// the state file ([`LowerTriangle`]; docs/PLAN.md tasks 294 and 371).
    c: LowerTriangle,
    /// Prior strength for the precision matrix `M⁻¹ = (C + s·prior·I)⁻¹`
    /// (docs/PLAN.md §4.7); `0` when none is wanted.
    ///
    /// The precision matrix is not stored. Schema-1 states tracked it by
    /// Sherman-Morrison, which has the same two failure modes as covariance
    /// form RLS (docs/IMPROVEMENTS.md C5): the division by `a` every row
    /// amplifies rounding asymmetry without bound, and a row that dominates
    /// the prior by `1/ulp` in some direction cancels the inverse to exactly
    /// zero there, which no later row can undo. [`Self::precision`] solves
    /// `M X = I` from the co-moments instead, which cannot drift, and is only
    /// paid for when partial correlations are read.
    #[serde(default)]
    precision_prior: f64,
    /// Row scratch: `x - m`, the deviations the co-moment update needs `k`
    /// times each (docs/ENHANCEMENTS.md E48). Not part of the state -- serde
    /// skips it and [`PartialEq`] ignores it, so a round-tripped accumulator
    /// still compares equal to the one that wrote it.
    #[serde(skip)]
    dev: Scratch,
    /// The co-moments laid into a square for a block's merge where the
    /// matrix is one piece, no wider than a leaf ([`par::merge_lower`]):
    /// kept, so a merge allocates none; a wider matrix's pieces run in their
    /// threads' own buffers and leave it empty. Not state, as `dev`.
    #[serde(skip)]
    square: Scratch,
    /// A block's merge's per-feature columns, five of `k` each: the
    /// residue `delta`, the residue and scatter of the deviations as a
    /// variance takes them (`delta_c`, `ssq`), which features had one
    /// resolved (`touched`, 0 or 1), and the means' difference as a
    /// variance takes it (`big_c`). Kept, so a merge allocates none of
    /// them (docs/PLAN.md task 602 at merge). Not state, as `dev`.
    #[serde(skip)]
    cols: Scratch,
    /// A blocked Gram's merges' rounding, bounded as they happen
    /// ([`merge_bound::MergeBound`]; docs/PLAN.md task 308): what lets the
    /// ridge's shortcut read a blocked Gram's system. Not state: serde skips
    /// it, [`PartialEq`] ignores it, and a loaded accumulator rebuilds it at
    /// its next merge from the matrix itself.
    #[serde(skip)]
    merged: merge_bound::MergeBound,
    /// Decaying scale `s` on that prior. It must decay by the *same* factor
    /// `a` the co-moments do, not by `lam`, so that `M` stays a fixed multiple
    /// of what it would be with a constant prior:
    /// `M' = a·C + a·b·δδᵀ + a·s·prior·I = a·(M + b·δδᵀ)`. Like RLS's `P₀`,
    /// this makes the prior fade as data accumulates.
    #[serde(default)]
    precision_scale: f64,
    /// Threads the `k²` work runs on ([`Self::set_threads`]). Not state:
    /// serde skips it, a restored accumulator runs on one until its owner
    /// sets it again, and [`PartialEq`] ignores it.
    #[serde(skip)]
    threads: Threads,
    /// Per feature, the value it has held on every row learned since it last
    /// changed, and the learned row that started the run ([`crate::Runs`]):
    /// what lets a window say that a feature held one value over it, which
    /// its subtraction cannot (docs/PLAN.md task 94).
    /// Empty in a state written before schema 16: the next learned row starts
    /// them, and until one covers a window the window reads that feature's
    /// spread from the subtraction, as schema 15 did. Always written: only
    /// `pending` may skip, last.
    #[serde(default)]
    runs: Runs,
    /// Learned rows so far: what the runs' start rows count in, and what a
    /// window's snapshot records. Ahead of `pending`.
    #[serde(default)]
    rows_learned: u64,
    /// What each mean in `m` leaves out: the mean is `m[i] + m_lo[i]`, a pair
    /// no step is rounded off ([`crate::comp`]; docs/PLAN.md task 101). A
    /// plain mean given one value row after row stopped a few rounding steps
    /// short of it, and left the co-moments on that gap. One per mean, as
    /// `m` is ([`Self::has_shape`]).
    m_lo: Vec<f64>,
    /// Rows buffered for a blocked Gram update, and `w_sum` as it stood when
    /// the block opened (the merge needs the pre-block weight, and the
    /// scalars have moved on by then).
    ///
    /// Empty and `0` unless [`Self::set_block_rows`] asked for blocking,
    /// which only `ewridge` does: blocking pays where the Gram is read on a
    /// schedule, and a model emitting per-row statistics would flush every
    /// row for nothing (docs/PLAN.md task 71).
    ///
    /// Skipped while off. A state is written with
    /// `rmp_serde::to_vec_named`, a map read back by name, so where a field
    /// sits does not move the file (`crates/rheon-core/tests/state_encoding.rs`).
    #[serde(default, skip_serializing_if = "Pending::is_off")]
    pending: Pending,
    /// What `q_sum`'s adds left out, at its power of two
    /// ([`crate::sqsum::add_pair`]), kept only where a window without decay
    /// subtracts a snapshot of the sum ([`Self::keep_square_lo`]), whose
    /// Kish size then keeps its digits past a row far heavier than the
    /// window's. `None`, and not written, everywhere else.
    /// Last, beside the other field skipped while empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    q_lo: Option<f64>,
}

crate::clone_fields!(EwCov {
    k,
    w_sum,
    q_sum,
    q_lo,
    prior_scale,
    m,
    c,
    precision_prior,
    dev,
    square,
    cols,
    merged,
    precision_scale,
    threads,
    runs,
    rows_learned,
    m_lo,
    pending
});

/// The sum of squared weights' add, with its low part where one is kept
/// ([`EwCov::keep_square_lo`]). Always inlined, so a sum that keeps no
/// low part runs [`crate::sqsum::add`]'s plain path inline, as before the
/// pairs.
#[inline(always)]
fn add_square(q: &mut f64, s: &mut i32, lo: &mut Option<f64>, lam: f64, w: f64) {
    match lo {
        None => crate::sqsum::add(q, s, lam, w),
        Some(lo) => crate::sqsum::add_pair(q, s, lo, lam, w),
    }
}

impl EwCov {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            w_sum: 0.0,
            q_sum: crate::sqsum::KishSum::of(Some(0.0)),
            q_lo: None,
            prior_scale: 1.0,
            m: vec![0.0; k],
            c: LowerTriangle::zeros(k),
            dev: Scratch(Vec::with_capacity(k)),
            square: Scratch::default(),
            cols: Scratch::default(),
            merged: merge_bound::MergeBound::default(),
            precision_prior: 0.0,
            precision_scale: 1.0,
            threads: Threads::default(),
            runs: Runs::new(k),
            rows_learned: 0,
            m_lo: vec![0.0; k],
            pending: Pending::default(),
        }
    }

    /// This accumulator with no runs kept ([`Runs::off`]): for an owner
    /// without a window, the one reader of them (docs/PLAN.md task 128).
    #[must_use]
    pub fn without_runs(mut self) -> Self {
        self.runs = Runs::off();
        self
    }

    /// Whether this accumulator keeps runs for a window to read.
    pub fn keeps_runs(&self) -> bool {
        !self.runs.is_off()
    }

    /// Keep no runs from here: for a restored owner without a window, whose
    /// state may have been written before the flag (review 2026-09-26, C4).
    pub fn set_runs_off(&mut self) {
        self.runs = Runs::off();
    }

    /// What mean `i`'s double leaves out ([`crate::comp`]).
    #[cfg(test)]
    pub(crate) fn mean_lo(&self, i: usize) -> f64 {
        self.m_lo[i]
    }

    /// What each mean's double leaves out, one per mean.
    pub(crate) fn means_lo(&self) -> &[f64] {
        &self.m_lo
    }

    /// `x`'s deviation from mean `i`, the pair's ([`crate::comp::dev`]): good to
    /// a rounding of itself where `x` is near the mean, as a deviation from
    /// the double [`Self::mean`] is not.
    #[inline]
    pub fn deviation(&self, i: usize, x: f64) -> f64 {
        crate::comp::dev(x, self.m[i], self.m_lo[i])
    }

    /// The value feature `i` has held on every learned row from the `row`-th
    /// on; `None` where it moved since, has no learned row yet, or the runs
    /// are unknown (a state written before them). By row since the review
    /// of 2026-09-25 (`crate::Runs`).
    pub fn held_from(&self, i: usize, row: u64) -> Option<f64> {
        self.runs.started_by(self.k, i, row)
    }

    /// Learned rows so far: the count a window's snapshot records, in which
    /// the runs' start rows are indices.
    pub fn rows_learned(&self) -> u64 {
        self.rows_learned
    }

    /// Same, with a prior for the precision matrix `(C + s·prior·I)⁻¹`, so
    /// that [`Self::precision`] and partial correlations are available.
    ///
    /// `prior` regularizes the inverse and must be `> 0`: the centered
    /// co-moment matrix starts at zero and is singular until `k` independent
    /// rows have been seen, so there is nothing to invert without it.
    /// An accumulator standing at the given weight, means and **centred**
    /// co-moments, rather than at zero: the state a caller who already has
    /// the moments wants to filter with (`hmm`'s `means`/`covs`, a state
    /// lifted out of a fitted `ew_class`). `comoments` is row-major `k*k`, and
    /// only its lower triangle is read ([`LowerTriangle`]).
    ///
    /// The decaying prior scale starts at 1, as it does for a fresh
    /// accumulator, so the ridge behaves as if this were the first row.
    pub fn from_moments(
        k: usize,
        w_sum: f64,
        means: &[f64],
        comoments: &[f64],
        prior: f64,
    ) -> Result<Self, String> {
        if means.len() != k || comoments.len() != k * k {
            return Err(format!(
                "{k} columns need {k} means and {} co-moments, but there are {} and {}. Give \
                 one mean for each column and one co-moment for each pair of columns.",
                k * k,
                means.len(),
                comoments.len()
            ));
        }
        if w_sum < 0.0 || !w_sum.is_finite() {
            return Err(format!(
                "the weight of the rows must be finite and at least 0, but it is {w_sum}. Give a \
                 finite weight of at least 0."
            ));
        }
        let mut ew = Self::with_precision_prior(k, prior)?;
        ew.w_sum = w_sum;
        // The squared weights behind a given weight are not given: unknown,
        // as in a state before they were kept, so Kish's size is too. A
        // squared weight of 0 beside a weight of 100 made it 10,201 rows
        // after one more (review 2026-11-23, COV-2).
        if w_sum > 0.0 {
            ew.q_sum = crate::sqsum::KishSum::of(None);
        }
        ew.m.copy_from_slice(means);
        ew.c.copy_from(comoments);
        Ok(ew)
    }

    /// An accumulator standing at the given weight, means and centred
    /// co-moments (`k × k`, row-major), with no precision prior: a mixture's
    /// component entered at its start's fit.
    pub(crate) fn at_moments(k: usize, w_sum: f64, means: &[f64], comoments: &[f64]) -> Self {
        debug_assert!(means.len() == k && comoments.len() == k * k && w_sum >= 0.0);
        let mut ew = Self::new(k);
        ew.w_sum = w_sum;
        // As [`Self::from_moments`]: the squared weights behind a given
        // weight are not given, so Kish's size is unknown (review 584,
        // M11-11 (f)).
        if w_sum > 0.0 {
            ew.q_sum = crate::sqsum::KishSum::of(None);
        }
        ew.m.copy_from_slice(means);
        ew.c.copy_from(comoments);
        ew
    }

    pub fn with_precision_prior(k: usize, prior: f64) -> Result<Self, String> {
        if prior <= 0.0 || !prior.is_finite() {
            return Err(format!(
                "EwCov::with_precision_prior: prior must be finite and above 0, but it is \
                 {prior}. Pass a finite positive prior."
            ));
        }
        let mut ew = Self::new(k);
        ew.precision_prior = prior;
        ew.precision_scale = 1.0;
        Ok(ew)
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.k
    }

    /// Whether the accumulator is over `k` slots with its vectors sized to
    /// match: what a restored state must hold to be updated (review
    /// 2026-09-18, B3).
    pub fn has_shape(&self, k: usize) -> bool {
        self.k == k && self.m.len() == k && self.c.len() == k * k && self.m_lo.len() == k
    }

    /// Whether the accumulator's weights and prior scales are ones a stream
    /// writes: finite and not negative, with a valid Kish scale exponent
    /// (review 2026-11-23, STATE-3).
    pub(crate) fn has_valid_weights(&self) -> bool {
        let non_neg = |v: f64| v.is_finite() && v >= 0.0;
        non_neg(self.w_sum)
            && non_neg(self.prior_scale)
            && non_neg(self.precision_prior)
            && non_neg(self.precision_scale)
            && self.q_sum.q.is_none_or(non_neg)
            && self.q_lo.is_none_or(f64::is_finite)
            && crate::sqsum::scale_fits(self.q_sum.s)
            && (!self.has_pending()
                || (non_neg(self.pending.w_open)
                    && self.pending.w.iter().copied().all(non_neg)
                    && self.pending.lam.iter().all(|l| (0.0..=1.0).contains(l))))
    }

    pub fn has_precision_prior(&self) -> bool {
        self.precision_prior > 0.0
    }

    /// Current decaying scale `s` on the precision prior (see the field).
    pub fn precision_scale(&self) -> f64 {
        self.precision_scale
    }

    /// The precision matrix `(C + s·prior·I)⁻¹`, row-major `k*k` and exactly
    /// symmetric, solved from the co-moments by Cholesky (`solve_spd`, so a
    /// numerically indefinite `M` gets the same jitter the regressions use).
    /// `None` when no prior was configured or the solve fails.
    pub fn precision(&self) -> Option<Vec<f64>> {
        self.precision_with_log_det().map(|(p, _)| p)
    }

    /// [`Self::precision`] together with `ln det(C + s·prior·I)` from the
    /// same Cholesky factorization.
    pub(crate) fn precision_with_log_det(&self) -> Option<(Vec<f64>, f64)> {
        debug_assert!(
            !self.has_pending(),
            "EwCov: read the moments with a block still pending; call `flush()` first"
        );
        if !self.has_precision_prior() {
            return None;
        }
        #[cfg(test)]
        PRECISION_INVERSES.with(|n| n.set(n.get() + 1));
        let k = self.k;
        let mut m = self.c.to_full();
        let mut eye = vec![0.0; k * k];
        for i in 0..k {
            m[i * k + i] += self.precision_prior * self.precision_scale;
            eye[i * k + i] = 1.0;
        }
        // Columns of the solution are columns of the inverse; the identity is
        // symmetric, so its column-major layout is the same array.
        let (x, log_det) = crate::solve::solve_spd_with_log_det(&m, &eye, k, k)?;
        let mut p = vec![0.0; k * k];
        for i in 0..k {
            for j in i..k {
                let v = 0.5 * (x[j * k + i] + x[i * k + j]);
                p[i * k + j] = v;
                p[j * k + i] = v;
            }
        }
        (p.iter().all(|v| v.is_finite()) && log_det.is_finite()).then_some((p, log_det))
    }

    #[inline]
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Kish's effective sample size `W^2 / Q`: the number of *equally*
    /// weighted rows that carry the information these moments hold
    /// (docs/ENHANCEMENTS.md E45). `(1 + lam^d) / (1 - lam^d)` in the limit
    /// for unit weights `d` clock units apart.
    ///
    /// `None` before the first row, and for a state written before task 38
    /// (see the `q_sum` field). It is what a standard error from these
    /// moments must divide by: `n_eff` counts weight, not rows, so it is not
    /// a sample size.
    #[inline]
    pub fn n_kish(&self) -> Option<f64> {
        let s = self.q_sum.s;
        self.q_sum
            .q
            .and_then(|q| crate::sqsum::count(self.w_sum, q, s))
    }

    /// `Sum w^2` behind these moments, or `None` for a pre-task-38 state:
    /// 0 where it is below the doubles, which [`Self::n_kish`] reads in
    /// parts.
    #[inline]
    pub fn q_sum(&self) -> Option<f64> {
        let s = self.q_sum.s;
        if s == 0 {
            self.q_sum.q
        } else {
            self.q_sum.q.map(|q| crate::sqsum::value(q, s))
        }
    }

    /// [`Self::q_sum`] in parts, `(q, s)` of `q · 4^s`, which hold it where it
    /// is below the doubles.
    #[inline]
    pub(crate) fn q_parts(&self) -> Option<(f64, i32)> {
        self.q_sum.q.map(|q| (q, self.q_sum.s))
    }

    /// What [`Self::q_sum`]'s adds left out, at its scale: `None` where it
    /// is not kept ([`Self::keep_square_lo`]) or there is no sum.
    #[inline]
    pub fn q_lo(&self) -> Option<f64> {
        self.q_sum.q?;
        let s = self.q_sum.s;
        self.q_lo.map(|lo| {
            if s == 0 {
                lo
            } else {
                crate::sqsum::value(lo, s)
            }
        })
    }

    /// Keep what the sum of squared weights' adds leave out from here on
    /// ([`crate::sqsum::add_pair`]): for a window without decay, which
    /// subtracts a snapshot of the sum. A sum that kept none starts its low
    /// part at 0, so a window whose boundary snapshot is taken from here on
    /// reads its own sum exactly; one before it holds none, and reads the
    /// plain difference.
    pub fn keep_square_lo(&mut self) {
        if self.q_lo.is_none() {
            self.q_lo = Some(0.0);
        }
    }

    /// Keep no low part: a window's view, of which no snapshot is taken.
    pub(crate) fn drop_square_lo(&mut self) {
        self.q_lo = None;
    }

    /// The factor that makes these moments' covariance unbiased,
    /// `W² / (W² − Q)` with `Q = Σw²` beside `W = Σw`: Polars' correction
    /// for `ewm_var(bias=False)`, in its arithmetic (`polars-compute`'s
    /// `ewm/cov.rs`, `EwmCovState::update_iter`), and the reliability
    /// weights' `V₁² / (V₁² − V₂)`. It is `n / (n − 1)` at Kish's size
    /// `n = W² / Q` ([`Self::n_kish`]), Bessel's correction at the number of
    /// equally weighted rows the moments are worth, so `n` unit rows with
    /// no decay give `n / (n − 1)`, `ddof = 1`.
    ///
    /// NaN where it is not defined: `W² − Q` is `2 Σᵢ<ⱼ wᵢwⱼ`, zero with at
    /// most one row of weight -- before any, on the first, and where every
    /// other row weighed 0 -- and a single value has no spread to correct,
    /// as Polars gives null there. NaN too where `Q` is not known or is 0
    /// beside a weight (a window whose sum of squares kept no digit,
    /// [`crate::truncated`]), as [`Self::n_kish`] gives `None`. Read, never
    /// stored: the moments themselves stay the weighted means.
    ///
    /// `W² − Q` is a difference of two roundings, each good to `ε W²`, so it
    /// is read only above `64 ε W²` (`n / (n − 1)` under about `7e13`),
    /// where those roundings move the factor by under a thirty-second of
    /// itself. One row of weight after a decay leaves `W²` and `Q` an ulp
    /// apart, and below that margin the factor was `6.8e15` where it is
    /// undefined: a condition on the quantity, not on a count of rows.
    pub fn unbiased_factor(&self) -> f64 {
        /// The rounding margin on `W² − Q`, a multiple of `ε W²`.
        const MARGIN: f64 = 64.0 * f64::EPSILON;
        if self.q_sum.s != 0 {
            // Weights whose squares are kept at a power of two of their
            // own: `n / (n − 1)` at Kish's size, which they keep.
            return match self.n_kish() {
                Some(n) if n - 1.0 > MARGIN * n && n.is_finite() => n / (n - 1.0),
                _ => f64::NAN,
            };
        }
        let w2 = self.w_sum * self.w_sum;
        match self.q_sum.q {
            Some(q) if q > 0.0 && w2 - q > MARGIN * w2 && w2.is_finite() => w2 / (w2 - q),
            _ => f64::NAN,
        }
    }

    #[inline]
    pub fn prior_scale(&self) -> f64 {
        self.prior_scale
    }

    #[inline]
    pub fn mean(&self, i: usize) -> f64 {
        debug_assert!(
            !self.has_pending(),
            "EwCov: read the moments with a block still pending; call `flush()` first"
        );
        self.m[i]
    }

    /// Raw (uncentered) second moment `E_w[x_i x_j]`, reconstructed from the
    /// centered co-moment. Use [`Self::cov`] wherever a *centered* quantity is
    /// wanted: going through `raw` and subtracting the means again reintroduces
    /// exactly the cancellation this representation avoids.
    #[inline]
    pub fn raw(&self, i: usize, j: usize) -> f64 {
        debug_assert!(
            !self.has_pending(),
            "EwCov: read the moments with a block still pending; call `flush()` first"
        );
        self.c.get(self.k, i, j) + self.m[i] * self.m[j]
    }

    /// Centered covariance, held directly, read from the lower triangle
    /// whichever way round `(i, j)` is asked for.
    #[inline]
    pub fn cov(&self, i: usize, j: usize) -> f64 {
        debug_assert!(
            !self.has_pending(),
            "EwCov: read the moments with a block still pending; call `flush()` first"
        );
        self.c.get(self.k, i, j)
    }

    /// The centered co-moment matrix, `k*k` — the EW analogue of the
    /// centered `X'X / n` -- kept as its lower triangle: read an entry with
    /// [`LowerTriangle::get`], take its packed rows with
    /// [`LowerTriangle::packed`], and take a whole symmetric matrix with
    /// [`LowerTriangle::to_full`].
    ///
    /// This is the accumulator every solve reads, exposed so a caller can do
    /// something *other than* our solve with it: a custom penalty, an
    /// information criterion, `cond(G)`, a scree plot, forward stepwise or
    /// orthogonal matching pursuit — none of which needs a second pass over
    /// data that was never materialized (docs/ENHANCEMENTS.md E30).
    #[inline]
    pub fn comoments(&self) -> &LowerTriangle {
        debug_assert!(
            !self.has_pending(),
            "EwCov: read the moments with a block still pending; call `flush()` first"
        );
        &self.c
    }

    /// The EW mean vector, length `k`. Pairs with [`Self::comoments`]: the
    /// uncentered second moment is `c_ij + m[i]*m[j]` ([`Self::raw`]).
    pub fn means(&self) -> &[f64] {
        debug_assert!(
            !self.has_pending(),
            "EwCov: read the moments with a block still pending; call `flush()` first"
        );
        &self.m
    }

    /// Centered variance, floored at zero against rounding; a NaN stays NaN,
    /// where the floor read it as no spread at all (task 182).
    #[inline]
    pub fn var(&self, i: usize) -> f64 {
        debug_assert!(
            !self.has_pending(),
            "EwCov: read the moments with a block still pending; call `flush()` first"
        );
        crate::solve::clamp_rounding(self.cov(i, i))
    }

    /// Every [`Self::var`], `0..k` in turn, read down the diagonal of the
    /// packed rows without finding each row again.
    #[inline]
    pub(crate) fn vars(&self) -> impl Iterator<Item = f64> + '_ {
        debug_assert!(
            !self.has_pending(),
            "EwCov: read the moments with a block still pending; call `flush()` first"
        );
        self.c.diagonal().map(crate::solve::clamp_rounding)
    }

    /// The row's mixing factors `(a, b)` and the new weight, or `None` when
    /// the shipped update would return without changing anything: a negative
    /// weight, or no weight at all in the history and none on the row.
    ///
    /// Split out so the blocked path cannot drift from the rank-1 one. There
    /// is exactly one copy of this arithmetic and of [`Self::commit_scalars`],
    /// which is what makes `w_sum`, `q_sum`, `prior_scale` and
    /// `precision_scale` bit-identical whichever path ran (docs/PLAN.md task
    /// 71).
    fn step_factors(&self, lam: f64, w: f64) -> Option<(f64, f64, f64)> {
        if w < 0.0 {
            return None;
        }
        let w_new = lam * self.w_sum + w;
        if w_new <= 0.0 {
            return None;
        }
        Some((lam * self.w_sum / w_new, w / w_new, w_new))
    }

    /// The mixing factors `(a, b)` [`Self::update`] would step the row by,
    /// or `None` where it takes no step of the moments: the decay alone (a
    /// row of weight 0 with no weight left to age) or nothing at all. For an
    /// owner that keeps moments of its own in step with these, from the
    /// same arithmetic ([`crate::shrink::Fourth`]).
    pub(crate) fn mixing(&self, lam: f64, w: f64) -> Option<(f64, f64)> {
        if w == 0.0 && lam * self.w_sum == 0.0 {
            return None;
        }
        self.step_factors(lam, w).map(|(a, b, _)| (a, b))
    }

    /// Everything the row does that is not the `k*k` matrix or the mean.
    /// `O(1)`, so the blocked path runs it per row and nothing emitted per
    /// row -- `n_eff`, `n_kish` -- can lag behind a pending block.
    fn commit_scalars(&mut self, lam: f64, w: f64, a: f64, w_new: f64) {
        // The precision prior decays with the co-moments. `a == 0` only on
        // the very first observation, when the whole history is discarded and
        // the centered co-moments are exactly zero: the prior starts over.
        self.precision_scale = if a <= 0.0 {
            1.0
        } else {
            self.precision_scale * a
        };
        self.w_sum = w_new;
        let crate::sqsum::KishSum { q, s } = &mut self.q_sum;
        if let Some(q) = q.as_mut() {
            // `W` decays by `lam`, so its square decays by `lam^2`; the row
            // adds `w^2`, at the sum's own power of two. Kish's `n` is then
            // `W^2 / Q`.
            add_square(q, s, &mut self.q_lo, lam, w);
        }
        self.prior_scale *= lam;
    }

    /// How many rows a blocked Gram update holds before merging. `0` is off,
    /// which is every model but `ewridge` (docs/PLAN.md task 71).
    pub fn set_block_rows(&mut self, block_rows: usize) {
        self.flush();
        self.pending.block_rows = block_rows;
        // The moments may have moved by rank-one steps the bound never saw;
        // the next merge rebuilds it from the matrix.
        self.merged.forget();
    }

    /// Per feature, a bound on the rounding a blocked accumulator's merges
    /// left in its co-moments: `C = C* + E`, `C*` semidefinite, `|E| ≤ M`
    /// entrywise for a nonnegative semidefinite `M` whose diagonal this is
    /// (the condition module's docs, *A blocked Gram's bound*). `None`
    /// unless blocking is on, nothing is pending, and the bound is known --
    /// it is not after a load, a blend or a switch of blocking, until the
    /// next merge.
    pub(crate) fn merge_rounding(&self) -> Option<&[f64]> {
        if self.pending.block_rows == 0 || self.has_pending() {
            return None;
        }
        self.merged.get(self.k)
    }

    pub fn block_rows(&self) -> usize {
        self.pending.block_rows
    }

    /// Run the `k²` work -- the per-row rank-1 update, a block's merge in
    /// [`Self::flush`] -- on up to `threads` threads of the current rayon
    /// pool (`0` is taken as `1`), and never on more than the pool has:
    /// [`usize::MAX`] is every thread of whichever pool runs it. The moments
    /// are the same bits at every count: the rank-1 update is one
    /// expression per entry, and a merge's product is cut into pieces fixed
    /// by `k` alone, each summed by one sequential call (the `par` module's
    /// doc). Configuration, not state: a restored accumulator runs on one
    /// thread until it is set again.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = Threads(threads.max(1));
    }

    /// The thread count [`Self::set_threads`] set; `1` unless it did.
    pub fn threads(&self) -> usize {
        self.threads.0
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.lam.is_empty()
    }

    /// The accumulator with any held block merged in, for a reader that
    /// must not move the model's block boundary: the bank's `gram()` and a
    /// closed row read mid-block, and where they fall in the stream is the
    /// user's business, not the update schedule's. Borrows when nothing is
    /// pending, which is every model but a blocked `ewridge`.
    pub fn flushed(&self) -> std::borrow::Cow<'_, Self> {
        if self.has_pending() {
            let mut merged = self.clone();
            merged.flush();
            std::borrow::Cow::Owned(merged)
        } else {
            std::borrow::Cow::Borrowed(self)
        }
    }

    /// Hold the row for a blocked merge, advancing the scalars now.
    ///
    /// A row the shipped update would ignore is not held: [`Self::step_factors`]
    /// returning `None` means nothing changes at all, not even the decay, so
    /// buffering it would put a row in the block that contributed no weight
    /// and no `lam`. Every held row therefore committed, which is what lets
    /// the suffix products in [`Self::flush`] be taken over the buffer as it
    /// stands.
    fn buffer<R: Rider>(&mut self, x: &[f64], lam: f64, w: f64, rider: &mut R) {
        let Some((a, _b, w_new)) = self.step_factors(lam, w) else {
            return;
        };
        if self.pending.lam.is_empty() {
            self.pending.w_open = self.w_sum;
        }
        self.pending.x.extend_from_slice(x);
        self.pending.lam.push(lam);
        self.pending.w.push(w);
        self.commit_scalars(lam, w, a, w_new);
        rider.held();
        if self.pending.len() >= self.pending.block_rows {
            self.flush_riding(rider);
        }
    }

    /// Rows held for the next merge.
    pub(crate) fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Merge the held rows into the mean and co-moments.
    ///
    /// With `Λᵢ` the decay from row `i` to the end of the block and
    /// `uᵢ = wᵢ·Λᵢ` the row's weight discounted to that point, two passes
    /// over the block -- it is in memory, so the second is free -- and one
    /// product:
    ///
    /// ```text
    /// m_B = Σ uᵢ xᵢ / U         (pass one, on rows shifted by one of them)
    /// dᵢ  = xᵢ − m_B            (pass two, in place)
    /// S   = Σ uᵢ dᵢ dᵢᵀ         (the rank-B product, half a GEMM)
    /// δ   = Σ uᵢ dᵢ / U         (the rounding residue of m_B; ≈ 0)
    /// Δ   = (m_B − m_A) + δ     (the two means' difference)
    /// C'  = (W_A·C_A + S − U·δδᵀ)/W' + (W_A·U/W'²)·ΔΔᵀ
    /// m'  = m_A + (U/W')·Δ
    /// ```
    ///
    /// Where the rows are centred is the whole of the numerical question.
    /// A rank-B product's natural form is the uncentred `XᵀX`, and
    /// subtracting `W·mmᵀ` afterwards is the cancellation that cost E67 its
    /// variance at an offset of `1e7` (docs/PLAN.md task 66). Centring on the
    /// *running* mean `m_A` looks like the fix and is not: it is exact when
    /// the history is gone only if `W_A = 0` is special-cased, and it is
    /// wrong by half the variance when the history is merely *nearly* gone
    /// -- a decay of `1e-30` after a long gap leaves `m_A` where the old data
    /// was, and `S − U·δδᵀ` is then a difference of two numbers of order
    /// `U·(m_B − m_A)²`: measured at 49% of the block's variance at an offset
    /// of `1e7`. Centring on a *row* of the block halves that and no more,
    /// because the row before the gap still carries a sliver of weight and
    /// can be the one chosen. Centring on the block's own weighted mean is
    /// the two-pass algorithm, and leaves nothing to cancel: `S` is the
    /// block's scatter about its own mean, `δ` is rounding, and the between
    /// term is formed from a difference of two means -- which is what the
    /// rank-1 recursion does too, one row at a time.
    ///
    /// The product is `faer`'s, on the lower triangle only, then mirrored: a
    /// symmetric rank-B update is half a GEMM. Measured against the shipped
    /// rank-1 loop, single threaded, 256-row block: 6.6× at `k = 1,000` and
    /// `k = 2,000`, 4.6× at `k = 256`; a 64-row block gives 4.9×, 4.5× and
    /// 2.9×. The design probe's 9.5×/11.2× was a multithreaded product
    /// against a single-threaded baseline, and is not the number
    /// (docs/PLAN.md task 71). It runs on [`Self::set_threads`] threads, cut
    /// into pieces fixed by `k` alone, each summed by one sequential call, so
    /// the bits are the same at every count: a parallel product whose split
    /// followed the thread count would sum an entry in another order on
    /// another count (the `par` module, docs/PLAN.md task 225).
    ///
    /// `W'` is read from `w_sum`, which the per-row scalars already carried,
    /// so the merge cannot disagree with the count that was reported.
    pub fn flush(&mut self) {
        self.flush_riding(&mut NoRider);
    }

    /// [`Self::flush`], handing the block to `rider` between its two passes
    /// and its product ([`Block`]): the deviations from the block's mean
    /// and each row's weight, which the rider folds into moments of its own
    /// (`ewridge`'s targets, docs/PLAN.md task 257). The merge itself is the
    /// same operations on the same numbers with a rider or without; with one,
    /// the second pass scales the rows after the rider has read them,
    /// rather than in the same loop.
    pub(crate) fn flush_riding<R: Rider>(&mut self, rider: &mut R) {
        let n = self.pending.len();
        if n == 0 {
            return;
        }
        let drop_rows = |rider: &mut R| rider.fold(None);
        let k = self.k;
        debug_assert_eq!(self.pending.x.len(), n * k);
        debug_assert_eq!(self.pending.w.len(), n);
        if self.pending.x.len() != n * k || self.pending.w.len() != n {
            // Only a damaged state file can get here; the rows cannot be
            // trusted, and dropping them is the least wrong thing to do with
            // an accumulator whose scalars already counted them.
            drop_rows(rider);
            self.pending.clear_rows();
            return;
        }

        // Suffix decays: suf[i] is the product of every lam after row i, so
        // u[i] is what the row is worth at the end of the block.
        let mut u = vec![1.0f64; n + 1];
        for i in (0..n).rev() {
            u[i] = u[i + 1] * self.pending.lam[i];
        }
        let lam_all = u[0];
        for i in 0..n {
            u[i] = self.pending.w[i] * u[i + 1];
        }
        u.truncate(n);
        let w_a = lam_all * self.pending.w_open;
        let w_new = self.w_sum;
        // `w_sum` is positive here, always: `step_factors` refuses any row
        // that would not leave it so, and no row reaches the buffer without
        // it. A capped gap (`lam = 0`) is handled there rather than here --
        // it does not empty the accumulator, it makes the row's own weight
        // the whole of it. Both mutators that could break the invariant
        // (`decay`, `set_moments`) flush first. Kept as an assertion because
        // the alternative is dividing by zero below.
        debug_assert!(
            w_new > 0.0,
            "EwCov::flush with no weight: step_factors should have refused every held row"
        );
        if w_new <= 0.0 || w_new.is_nan() {
            drop_rows(rider);
            self.pending.clear_rows();
            return;
        }

        let u_sum: f64 = u.iter().sum();
        let Some(first) = u.iter().position(|&ui| ui > 0.0) else {
            // Held rows, no weight among them: the history only aged, and
            // `E_w` of a history that has merely aged is what it was.
            drop_rows(rider);
            self.pending.clear_rows();
            return;
        };
        let x = &mut self.pending.x;

        // Pass one: the block's own mean, summed on rows shifted by one of
        // them so the sum is at the block's spread rather than its level.
        let shift: Vec<f64> = x[first * k..(first + 1) * k].to_vec();
        let mut m_b = vec![0.0f64; k];
        for (i, &ui) in u.iter().enumerate() {
            if ui > 0.0 {
                let row = &x[i * k..(i + 1) * k];
                for ((mb, &xi), &si) in m_b.iter_mut().zip(row).zip(&shift) {
                    *mb += ui * (xi - si);
                }
            }
        }
        for (mb, &si) in m_b.iter_mut().zip(&shift) {
            *mb = si + *mb / u_sum;
        }

        // Pass two, in place: each row becomes sqrt(u) * (x - m_B), so that
        // D^T D is S. A zero-weight row becomes a zero row (finite * 0). The
        // residue is taken before the scaling. The rows keep their whole
        // deviations, which the co-moments between features and the means
        // take. Each variance takes its own as `crate::comp::resolved` reads
        // them, 0 within a rounding of the values they are taken between:
        // tallied beside the rows (`ssq`, and `delta_c` their residue), and
        // a feature any of them was resolved on (`touched`) has its variance
        // written from them after the merge.
        let cols = &mut self.cols.0;
        cols.clear();
        cols.resize(5 * k, 0.0);
        let (delta, rest) = cols.split_at_mut(k);
        let (delta_c, rest) = rest.split_at_mut(k);
        let (ssq, rest) = rest.split_at_mut(k);
        let (touched, big_c) = rest.split_at_mut(k);
        // Which features a row resolves on, read before any row is
        // touched: a block where none does -- every block but a rare one --
        // takes the centring it took before the rule, its variances' own
        // tallies being the co-moments' (`delta_c` is `delta`, and `ssq` is
        // read only for a feature `fix` names, from the centred rows).
        for row in x.chunks_exact(k).take(n) {
            for ((t, &v), &mb) in touched.iter_mut().zip(row).zip(&m_b) {
                let e = v - mb;
                let r = crate::comp::resolved(e, v, mb);
                *t = if r.to_bits() != e.to_bits() { 1.0 } else { *t };
            }
        }
        let resolves = touched.iter().any(|&t| t != 0.0);
        let centre =
            |row: &mut [f64], delta: &mut [f64], delta_c: &mut [f64], ssq: &mut [f64], ui: f64| {
                // The weight's test made once a row: the loops vectorize.
                if ui <= 0.0 || ui.is_nan() {
                    for (xi, &mb) in row.iter_mut().zip(&m_b) {
                        *xi -= mb;
                    }
                } else if !resolves {
                    for ((xi, &mb), dl) in row.iter_mut().zip(&m_b).zip(delta.iter_mut()) {
                        *xi -= mb;
                        *dl += ui * *xi;
                    }
                } else {
                    for ((((xi, &mb), dl), dc), sq) in row
                        .iter_mut()
                        .zip(&m_b)
                        .zip(delta.iter_mut())
                        .zip(delta_c.iter_mut())
                        .zip(ssq.iter_mut())
                    {
                        let v = *xi;
                        let e = v - mb;
                        let r = crate::comp::resolved(e, v, mb);
                        *xi = e;
                        *dl += ui * e;
                        *dc += ui * r;
                        *sq += ui * r * r;
                    }
                }
            };
        // `sqrt` is one of the operations IEEE 754 rounds exactly, so this
        // is the same on every platform (unlike `powi` or `exp`, which never
        // reach the state). Where `1/W'` is not a double -- a `W'` below
        // `5.6e-309`, in the subnormal range -- the rows are weighted by
        // their shares `uᵢ/W'` and the product taken whole, where `1/W'`
        // times it read `inf · 0` (docs/PLAN.md task 269); every other merge
        // keeps its bits.
        let inv_w = 1.0 / w_new;
        let shares = !inv_w.is_finite();
        let scale = |row: &mut [f64], ui: f64| {
            let root = if shares {
                (ui / w_new).sqrt()
            } else {
                ui.sqrt()
            };
            for xi in row.iter_mut() {
                *xi *= root;
            }
        };
        // Every row centred, then each scaled: the same expression for each
        // entry as centring and scaling a row at a time, and the centred
        // rows are there for the rider and for `ssq`.
        for (i, &ui) in u.iter().enumerate() {
            centre(&mut x[i * k..(i + 1) * k], delta, delta_c, ssq, ui);
        }
        for d in delta.iter_mut() {
            *d /= u_sum;
        }
        if resolves {
            for d in delta_c.iter_mut() {
                *d /= u_sum;
            }
        } else {
            // No deviation resolved: each `ui * r` summed was `ui * e`.
            delta_c.copy_from_slice(delta);
        }
        // Δ = m_B − m_A, with the residue folded in; m_A is the pair. The
        // covariance takes Δ as one double. The mean takes its two pieces
        // in turn: for a first block, or one far from the accumulator's
        // level, `(m_B − m_A) + δ` rounds δ away, and the pair would start
        // a rounding step off the block's mean.
        let d_hi: Vec<f64> = (0..k)
            .map(|i| crate::comp::dev(m_b[i], self.m[i], self.m_lo[i]))
            .collect();
        let big: Vec<f64> = d_hi.iter().zip(&*delta).map(|(h, d)| h + d).collect();
        // The two means' difference as a variance takes it: 0 within a
        // rounding of the two means (`crate::comp::resolved`), and the
        // residue of the deviations it took.
        for (i, bc) in big_c.iter_mut().enumerate() {
            *bc = crate::comp::resolved(d_hi[i], m_b[i], self.m[i]) + delta_c[i];
        }
        if !resolves {
            // A feature `fix` names with no deviation resolved -- a block
            // within a rounding of the history's mean -- reads its scatter,
            // `Σ uᵢ eᵢ²`, from the centred rows, in the rows' order.
            for f in 0..k {
                if big_c[f].to_bits() != big[f].to_bits() {
                    for (i, &ui) in u.iter().enumerate() {
                        if ui > 0.0 {
                            let e = x[i * k + f];
                            ssq[f] += ui * e * e;
                        }
                    }
                }
            }
        }
        if R::RIDES {
            rider.fold(Some(&Block {
                a: x.as_slice(),
                n,
                k,
                u: &u,
                m_b: &m_b,
                delta,
                threads: self.threads.workers(),
            }));
        }
        for (i, &ui) in u.iter().enumerate() {
            scale(&mut x[i * k..(i + 1) * k], ui);
        }
        let (delta, delta_c, ssq, touched) = (&*delta, &*delta_c, &*ssq, &*touched);
        let big_c = &*big_c;

        // C' on the lower triangle, which is all that is kept
        // ([`LowerTriangle`]): scale the history, add the product, then the
        // two rank-1 corrections -- each entry in that order, one piece of
        // the triangle at a time (`par::merge_lower`).
        let within = u_sum / w_new;
        let between = between_share(w_a, u_sum, w_new);
        let wi: Vec<f64> = delta.iter().map(|&di| within * di).collect();
        let bi: Vec<f64> = big.iter().map(|&gi| between * gi).collect();
        let fix: Vec<usize> = (0..k)
            .filter(|&i| touched[i] != 0.0 || big_c[i].to_bits() != big[i].to_bits())
            .collect();
        let old: Vec<f64> = {
            let packed = self.c.packed();
            fix.iter().map(|&i| packed[row_at(i) + i]).collect()
        };
        // The bound, rebuilt from the matrix where it is not known, before
        // the merge moves it.
        self.merged.open(&self.c, k);
        let merge = par::Merge {
            scale: w_a / w_new,
            alpha: if shares { 1.0 } else { inv_w },
            bi: &bi,
            wi: &wi,
            big: &big,
            delta,
        };
        par::merge_lower(
            self.c.packed_mut(),
            &mut self.square.0,
            k,
            x.as_slice(),
            n,
            &merge,
            self.threads.workers(),
        );
        self.merged.merged(
            &self.c,
            k,
            &merge_bound::MergeStep {
                n,
                scale: merge.scale,
                alpha: merge.alpha,
                between,
                within,
                u_sum,
                big: &big,
                delta,
                shares,
            },
        );
        // A variance a resolved deviation reached, written from its own
        // terms: the merge's expression for the entry with the resolved
        // scatter, residue and means' difference. Rare: a row within a
        // rounding of the block's mean, or a block within a rounding of the
        // history's.
        if !fix.is_empty() {
            let packed = self.c.packed_mut();
            for (&i, &o) in fix.iter().zip(&old) {
                let s = if shares {
                    ssq[i] / w_new
                } else {
                    inv_w * ssq[i]
                };
                let v = merge.scale * o
                    + s
                    + (between * big_c[i] * big_c[i] - within * delta_c[i] * delta_c[i]);
                packed[row_at(i) + i] = v;
            }
            self.merged.forget();
        }
        let share = u_sum / w_new;
        // The history's share: below `comp::FORGOTTEN` each mean is taken
        // from the block's back, `m_B − a·Δ` (`crate::comp::step_toward`;
        // review 2026-11-23, REG-7).
        let a = w_a / w_new;
        for ((i, mi), lo) in self.m.iter_mut().enumerate().zip(self.m_lo.iter_mut()) {
            if a < crate::comp::FORGOTTEN {
                (*mi, *lo) = (m_b[i], 0.0);
                if delta[i] != 0.0 {
                    crate::comp::add(mi, lo, delta[i]);
                }
                if a > 0.0 {
                    crate::comp::add(mi, lo, -(a * big[i]));
                }
                continue;
            }
            crate::comp::add(mi, lo, share * d_hi[i]);
            // A block of one row, or of one value, has no residue, and a
            // step of 0 could round the pair afresh (`crate::comp::add`).
            if delta[i] != 0.0 {
                crate::comp::add(mi, lo, share * delta[i]);
            }
        }
        self.pending.clear_rows();
    }

    /// One observation with decay factor `lam` (from [`crate::Decay::factor`])
    /// and row weight `w`. O(k^2) and allocation-free on the rank-1 path;
    /// with [`Self::set_block_rows`] on, the row is copied into the pending
    /// block and the `k^2` work is paid once per block by [`Self::flush`].
    ///
    /// `w` must be `>= 0`: these are weighted means, and a negative weight has
    /// no meaning here. Callers are expected to reject negative weights at the
    /// boundary (`rheon-polars` does, naming the offending row); a negative one
    /// reaching this far is a bug, so it is caught in debug builds and treated
    /// as a no-op in release rather than corrupting the accumulator.
    pub fn update(&mut self, x: &[f64], lam: f64, w: f64) {
        self.update_riding(x, lam, w, &mut NoRider);
    }

    /// Update only the means (and weights); leave the centred co-moments and
    /// precision prior scale bit-equal. Used by partial-learning `hmm`
    /// (`params` containing `'m'` without `'c'`).
    pub(crate) fn update_mean_only(&mut self, x: &[f64], lam: f64, w: f64) {
        self.flush();
        debug_assert_eq!(x.len(), self.k);
        if w > 0.0 {
            self.rows_learned += 1;
            self.runs.track(x, self.rows_learned);
        }
        if w == 0.0 && lam * self.w_sum == 0.0 {
            self.decay(lam);
            return;
        }
        let Some((a, b, w_new)) = self.step_factors(lam, w) else {
            return;
        };
        if b > 0.0 {
            let d = &mut self.dev.0;
            d.clear();
            d.extend(
                x.iter()
                    .zip(&self.m)
                    .zip(&self.m_lo)
                    .map(|((&xi, &mi), &li)| crate::comp::dev(xi, mi, li)),
            );
            if a < crate::comp::FORGOTTEN {
                crate::comp::from_rows(&mut self.m, &mut self.m_lo, d, x, a);
            } else {
                for ((mi, lo), &di) in self.m.iter_mut().zip(self.m_lo.iter_mut()).zip(d.iter()) {
                    crate::comp::add(mi, lo, b * di);
                }
            }
        }
        self.w_sum = w_new;
        let crate::sqsum::KishSum { q, s } = &mut self.q_sum;
        if let Some(q) = q.as_mut() {
            add_square(q, s, &mut self.q_lo, lam, w);
        }
        self.prior_scale *= lam;
    }

    /// Update only the centred co-moments about the frozen means; leave the
    /// means bit-equal (`C' = a·C + b·δδᵀ`). Used by partial-learning `hmm`
    /// (`params` containing `'c'` without `'m'`).
    pub(crate) fn update_cov_only(&mut self, x: &[f64], lam: f64, w: f64) {
        self.flush();
        debug_assert_eq!(x.len(), self.k);
        if w > 0.0 {
            self.rows_learned += 1;
            self.runs.track(x, self.rows_learned);
        }
        if w == 0.0 && lam * self.w_sum == 0.0 {
            self.decay(lam);
            return;
        }
        let Some((a, b, w_new)) = self.step_factors(lam, w) else {
            return;
        };
        let k = self.k;
        let d = &mut self.dev.0;
        if d.len() != k {
            d.resize(k, 0.0);
        }
        for (((di, &xi), &mi), &li) in d.iter_mut().zip(x).zip(&self.m).zip(&self.m_lo) {
            *di = crate::comp::dev(xi, mi, li);
        }
        let packed = self.c.packed_mut();
        for i in 0..k {
            let at = row_at(i);
            let b_di = b * d[i];
            for j in 0..i {
                packed[at + j] = a * packed[at + j] + b_di * d[j];
            }
            // The variance takes the deviation as `crate::comp::resolved`
            // reads it; the co-moments above take it whole.
            let r = crate::comp::resolved(d[i], x[i], self.m[i]);
            packed[at + i] = a * packed[at + i] + (b * r) * r;
        }
        self.merged.forget();
        self.commit_scalars(lam, w, a, w_new);
    }

    /// [`Self::update`], with `rider` told of the row if the block holds it
    /// and handed any block merged on the way ([`Rider`]): the one merge
    /// a full block brings, or the held rows a decay that takes the whole
    /// history merges before it.
    pub(crate) fn update_riding<R: Rider>(&mut self, x: &[f64], lam: f64, w: f64, rider: &mut R) {
        self.update_by(x, lam, w, rider, &mut EachRow);
    }

    /// [`Self::update`] with the co-moments' rank-one step held in `held`
    /// rather than taken ([`HeldSteps`]): every other number the row moves --
    /// the means, the weights, the prior's scale -- moves now, and the
    /// co-moments are behind until [`Self::merge_held`]. For an owner that
    /// replays many rows and reads the co-moments only after the last (the
    /// robust refit's passes); nothing may read them in between. On an
    /// accumulator that blocks its rows ([`Self::set_block_rows`]), whose
    /// merge reads the co-moments, the held steps are merged first and the
    /// row is an ordinary [`Self::update`].
    pub(crate) fn update_held(&mut self, x: &[f64], lam: f64, w: f64, held: &mut HeldSteps) {
        if self.pending.block_rows > 0 {
            self.merge_held(held);
            return self.update(x, lam, w);
        }
        self.update_by(x, lam, w, &mut NoRider, held);
    }

    /// The co-moments brought up to date with every step [`Self::update_held`]
    /// held, each entry's in the rows' order, to the bit of the rows taken
    /// one by one ([`HeldSteps`]).
    pub(crate) fn merge_held(&mut self, held: &mut HeldSteps) {
        if held.is_open() {
            self.merged.forget();
        }
        held.merge_into(self.c.packed_mut(), self.k);
    }

    /// [`Self::update_riding`], the co-moments' rank-one step taken by
    /// `step` ([`CoStep`]): at once ([`EachRow`]) or held ([`HeldSteps`]).
    #[inline(always)]
    fn update_by<R: Rider, S: CoStep>(
        &mut self,
        x: &[f64],
        lam: f64,
        w: f64,
        rider: &mut R,
        step: &mut S,
    ) {
        debug_assert_eq!(x.len(), self.k);
        debug_assert!(
            w >= 0.0,
            "EwCov::update requires a non-negative weight, got {w}"
        );
        // Every row with a weight counts for the runs, however light next to
        // the live weight: the window alone says what is nothing, by its own
        // weight (`crate::Runs`). A row below `EMPTY_FRACTION` of the live
        // weight counted for none, so a window of such rows, together above
        // the fraction, read each feature as held at the last heavy row's
        // value (review 2026-10-05, CE3).
        if w > 0.0 {
            self.rows_learned += 1;
            self.runs.track(x, self.rows_learned);
        }
        // A zero-weight row with no weight to come out of the update --
        // `lam·W` is 0: the decay took the whole history, from 1075
        // half-lives on, or there was none, a zero-weight head row -- is the
        // decay alone: the weight stays 0, and the prior's scale ages by
        // `lam`, as a row advances the clock (hard rule 9) and as `rls` ages
        // its factor. The update below is `0/0` there; refusing it kept the
        // history whole (task 115 (c), PLAN §12) but, at `W == 0`, left the
        // prior's scale at 1 across the row, 6.8e-2 from the definition
        // after two such rows (task 159, R1).
        if w == 0.0 && lam * self.w_sum == 0.0 {
            self.flush_riding(rider);
            return self.decay(lam);
        }
        if self.pending.block_rows > 0 {
            return self.buffer(x, lam, w, rider);
        }
        let Some((a, b, w_new)) = self.step_factors(lam, w) else {
            return;
        };
        // Weighted Welford: co-moments are updated from the deviations against
        // the OLD mean, then the mean is advanced.
        //
        // The deviations are computed once into `dev` and the inner loop runs
        // over slices rather than indices (docs/ENHANCEMENTS.md E48). Both
        // matter and both are free: the old form recomputed `x[j] - m[j]`
        // once per *row* of the matrix -- `k^2` subtractions where `k` will
        // do -- and indexed `c`, `x` and `m` by `j`, whose bounds checks kept
        // the loop from vectorising. Same operations in the same order, so
        // every golden value is unchanged; 14% off at `k = 4`, 65% at
        // `k = 16`, 45% at `k = 64` and 24% from there up.
        //
        // Each variance takes its deviation as `crate::comp::resolved` reads
        // it, 0 within a rounding of the values it is taken between; the
        // co-moments between two features and the means take it whole. The
        // loop notes only whether some deviation is resolved (one not 0 and
        // within the resolution, where `resolved` gives another number): a
        // rare row, whose variances are then written apart.
        let k = self.k;
        let d = &mut self.dev.0;
        if d.len() != k {
            d.resize(k, 0.0);
        }
        // `0 < |d| <= threshold`, as `resolved(d) == 0` with `d != 0` reads
        // it, without a branch: the loop vectorizes, and the rare row's
        // path is a call of its own, kept off this one.
        let mut any = false;
        for (((di, &xi), &mi), &li) in d.iter_mut().zip(x).zip(&self.m).zip(&self.m_lo) {
            *di = crate::comp::dev(xi, mi, li);
            let ad = di.abs();
            any |= (ad > 0.0) & (ad <= crate::comp::threshold(xi, mi));
        }
        if any {
            self.rank_one_resolved(x, a, b, step);
        } else {
            step.rank_one(self.c.packed_mut(), k, d, a, b, self.threads);
        }
        let d = &self.dev.0[..];
        // The precision prior decays with the co-moments. `a == 0` only on
        // the very first observation, when the whole history is discarded and
        // the centered co-moments are exactly zero: the prior starts over.
        // Each mean takes its step as a pair, so no part of it is rounded off
        // (docs/PLAN.md task 101); a row of weight 0 takes none
        // (`crate::comp::add` says why).
        if b > 0.0 && a < crate::comp::FORGOTTEN {
            // A history the decay all but forgot: each mean from the row
            // back (`crate::comp::step_toward`; review 2026-11-23, REG-7).
            crate::comp::from_rows(&mut self.m, &mut self.m_lo, d, x, a);
        } else if b > 0.0 {
            for ((mi, lo), &di) in self.m.iter_mut().zip(self.m_lo.iter_mut()).zip(d.iter()) {
                crate::comp::add(mi, lo, b * di);
            }
        }
        self.commit_scalars(lam, w, a, w_new);
    }

    /// [`Self::update_by`]'s co-moment step on a row with a resolved
    /// deviation (`crate::comp::resolved`), a rare row: any held steps
    /// first, then this row's step at once, each resolved variance written
    /// from the one before it. Out of line, so the common row's path stays
    /// as small as it was.
    #[cold]
    #[inline(never)]
    fn rank_one_resolved<S: CoStep>(&mut self, x: &[f64], a: f64, b: f64, step: &mut S) {
        #[cfg(test)]
        RESOLVED_STEPS.with(|n| n.set(n.get() + 1));
        let k = self.k;
        if step.settle(self.c.packed_mut(), k) {
            self.merged.forget();
        }
        let d = &self.dev.0;
        let packed = self.c.packed_mut();
        let old: Vec<f64> = (0..k).map(|i| packed[row_at(i) + i]).collect();
        EachRow.rank_one(packed, k, d, a, b, self.threads);
        for i in 0..k {
            let r = crate::comp::resolved(d[i], x[i], self.m[i]);
            if r.to_bits() != d[i].to_bits() {
                packed[row_at(i) + i] = a * old[i] + a * b * r * r;
            }
        }
    }

    /// Overwrite the moments directly. Used when two accumulators are mixed
    /// (see `EwRidge::blend_toward_long_run`); the caller is responsible for
    /// the mixture being a valid set of weighted moments. `centered` is a
    /// whole row-major `k*k` matrix of which only the lower triangle is read
    /// ([`LowerTriangle`]): a caller may fill that alone.
    pub fn set_moments(&mut self, mean: &[f64], centered: &[f64], w_sum: f64, q_sum: Option<f64>) {
        // Held rows are centred on the mean that was current when they were
        // held, and their merge reads `w_sum`. Replacing all three underneath
        // them would fold them into a state they were never measured against.
        // `EwRidge::blend_toward_long_run` is the caller that makes this
        // reachable the moment `ewridge` turns blocking on.
        self.flush();
        debug_assert_eq!(mean.len(), self.k);
        debug_assert_eq!(centered.len(), self.k * self.k);
        self.m.copy_from_slice(mean);
        self.m_lo.clear();
        self.m_lo.resize(self.k, 0.0);
        self.c.copy_from(centered);
        self.merged.forget();
        self.w_sum = w_sum;
        self.q_sum = crate::sqsum::KishSum::of(q_sum);
        self.q_lo = self.q_lo.map(|_| 0.0);
        // New moments stand for rows the runs never saw (a blend with the
        // slow twin, say), so no run is known to cover any of them: each
        // starts again from the next row. That can leave a window reading a
        // held feature from its subtraction, never the reverse.
        self.runs.forget();
    }

    /// No run stands any more, each starting again from the next learned
    /// row: after a row learned late (PLAN 670), which every snapshot
    /// younger than it holds already, so that the rows a window holds are no
    /// longer the last ones learned, and a run's count of them says nothing
    /// of the window's. A window then reads a held feature from its
    /// subtraction until a run starts after the late row, never the
    /// reverse.
    pub(crate) fn forget_runs(&mut self) {
        self.runs.forget();
    }

    /// [`Self::set_moments`] with the co-moments given as their lower
    /// triangle, packed ([`LowerTriangle::packed`]).
    pub(crate) fn set_moments_packed(
        &mut self,
        mean: &[f64],
        lower: &[f64],
        w_sum: f64,
        q_sum: Option<f64>,
    ) {
        // As `set_moments`, which says why each step is taken.
        self.flush();
        debug_assert_eq!(mean.len(), self.k);
        debug_assert_eq!(lower.len(), row_at(self.k));
        self.m.copy_from_slice(mean);
        self.m_lo.clear();
        self.m_lo.resize(self.k, 0.0);
        self.c.copy_from_packed(lower);
        self.merged.forget();
        self.w_sum = w_sum;
        self.q_sum = crate::sqsum::KishSum::of(q_sum);
        self.q_lo = self.q_lo.map(|_| 0.0);
        self.runs.forget();
    }

    /// The precision prior of a window's view, once `w_sum` is the window's,
    /// read as `sum` in sum form, the weight of the window's first learned
    /// row decayed to now ([`crate::window::FirstRows`]): its share is
    /// `sum / W_R`. A `sum` that is not a positive number, or a share past
    /// the doubles, leaves the scale as it was.
    pub(crate) fn set_window_prior(&mut self, sum: f64) {
        let v = sum / self.w_sum;
        if sum > 0.0 && v.is_finite() && v > 0.0 {
            self.precision_scale = v;
        }
    }

    /// `self` made `src.clone()` with [`Self::set_moments_packed`]`(mean,
    /// lower, w_sum, q_sum)` applied, field for field, writing over what
    /// `self` holds rather than allocating: what a window's view is kept in
    /// between rows ([`crate::window::truncated_into`]). Where `self` is not
    /// of `src`'s shape, or `src` holds a block (whose flush the clone
    /// would run), it is the clone.
    /// The precision prior's scale for these moments as a window cut from
    /// `src` whose rows have decayed by `f` since its start, once `w_sum` is
    /// the window's ([`window_precision_scale`]).
    pub(crate) fn scale_prior_to_window_of(&mut self, src: &EwCov, f: Option<f64>) {
        self.precision_scale = window_precision_scale(src.precision_scale, f, self.w_sum);
    }

    pub(crate) fn set_window_of(
        &mut self,
        src: &EwCov,
        mean: &[f64],
        lower: &[f64],
        w_sum: f64,
        q_sum: Option<f64>,
        f: Option<f64>,
    ) {
        let held = src.has_pending() || !src.pending.x.is_empty() || !src.pending.w.is_empty();
        if held || !self.has_shape(src.k) || self.c.packed().len() != row_at(src.k) {
            *self = src.clone();
            self.set_moments_packed(mean, lower, w_sum, q_sum);
            self.q_lo = None;
            self.scale_prior_to_window_of(src, f);
            return;
        }
        // Every field named, so a field added to `EwCov` is a compile error
        // here until it is copied (or said not to need it).
        let EwCov {
            k: _,
            w_sum: _,
            q_sum: _,
            q_lo: _,
            prior_scale,
            m: _,
            c: _,
            precision_prior,
            dev: _,
            square: _,
            cols: _,
            merged: _,
            precision_scale,
            threads,
            runs,
            rows_learned,
            m_lo: _,
            pending,
        } = src;
        self.prior_scale = *prior_scale;
        self.precision_prior = *precision_prior;
        self.precision_scale = window_precision_scale(*precision_scale, f, w_sum);
        self.threads = *threads;
        self.rows_learned = *rows_learned;
        // `set_moments_packed` forgets the runs and keeps whether they are
        // kept at all; a clone's held block is none, `src` holding none.
        self.runs.forget_as(runs);
        self.pending.clear_rows();
        self.pending.block_rows = pending.block_rows;
        self.pending.w_open = pending.w_open;
        // `set_moments_packed`'s, the flush having nothing to merge.
        self.m.copy_from_slice(mean);
        self.m_lo.fill(0.0);
        self.c.copy_from_packed(lower);
        self.merged.forget();
        self.w_sum = w_sum;
        self.q_sum = crate::sqsum::KishSum::of(q_sum);
        // A window's view: no snapshot is taken of it.
        self.q_lo = None;
    }

    /// `self` with its co-moments shrunk, `(1 − s) C + s T`
    /// ([`crate::shrink`]), into `dst`, written over rather than allocated
    /// where `dst` is of `self`'s shape: every other number the reads take
    /// -- the means, the weights, the ridge -- is `self`'s. The runs are not
    /// copied: a window's truncation, their one reader, is done by then.
    pub(crate) fn shrunk_into(
        &self,
        dst: &mut Option<EwCov>,
        s: f64,
        target: crate::shrink::TargetKind<'_>,
    ) {
        let fits = dst
            .as_ref()
            .is_some_and(|d| d.has_shape(self.k) && d.c.packed().len() == self.c.packed().len());
        let held = self.has_pending() || !self.pending.x.is_empty() || !self.pending.w.is_empty();
        if !fits || held {
            *dst = Some(self.flushed().into_owned());
        }
        let Some(out) = dst.as_mut() else {
            return;
        };
        if fits && !held {
            {
                let d = &mut *out;
                // Every field named, so a field added to `EwCov` is a
                // compile error here until it is copied.
                let EwCov {
                    k,
                    w_sum,
                    q_sum,
                    q_lo,
                    prior_scale,
                    m,
                    c: _,
                    precision_prior,
                    dev: _,
                    square: _,
                    cols: _,
                    merged: _,
                    precision_scale,
                    threads,
                    runs,
                    rows_learned,
                    m_lo,
                    pending,
                } = self;
                d.k = *k;
                d.w_sum = *w_sum;
                d.q_sum = *q_sum;
                d.q_lo = *q_lo;
                d.prior_scale = *prior_scale;
                d.m.copy_from_slice(m);
                d.precision_prior = *precision_prior;
                d.precision_scale = *precision_scale;
                d.threads = *threads;
                d.runs.forget_as(runs);
                d.rows_learned = *rows_learned;
                d.m_lo.copy_from_slice(m_lo);
                d.pending.clear_rows();
                d.pending.block_rows = pending.block_rows;
                d.pending.w_open = pending.w_open;
            }
        }
        crate::shrink::shrink_into(self.c.packed(), self.k, s, target, out.c.packed_mut());
        out.merged.forget();
    }

    /// Age the accumulator without adding data (pure decay: means unchanged,
    /// only the effective count shrinks).
    pub fn decay(&mut self, lam: f64) {
        // A held block snapshots `w_sum` as `w_open`; ageing `w_sum` under it
        // would leave the merge computing `W_A` from a weight that no longer
        // exists. Merge first, then age -- which is also the order the rows
        // arrived in.
        self.flush();
        self.w_sum *= lam;
        let crate::sqsum::KishSum { q, s } = &mut self.q_sum;
        if let Some(q) = q.as_mut() {
            // `λ² Q`, at the sum's own power of two where `λ²` would take
            // it below the doubles (`crate::sqsum::add`).
            add_square(q, s, &mut self.q_lo, lam, 0.0);
        }
        self.prior_scale *= lam;
    }

    /// Rescale the accumulator's total weight by `factor > 0` without changing
    /// means, co-moments, or `prior_scale`. Used when migrating a schema `<76`
    /// quantile band accumulator from `2 * width`-scaled to unit-score weights.
    pub(crate) fn scale_weight(&mut self, factor: f64) {
        if !(factor > 0.0 && factor.is_finite()) {
            return;
        }
        self.flush();
        let next = self.w_sum * factor;
        if !next.is_finite() {
            return;
        }
        self.w_sum = next;
        let crate::sqsum::KishSum { q, s } = &mut self.q_sum;
        if let Some(q) = q.as_mut() {
            add_square(q, s, &mut self.q_lo, factor, 0.0);
        }
    }

    /// [`Self::decay`] `count` times by the same `lam`: each sum takes the
    /// same products in the same order, but the block is merged once and the
    /// Kish sum's low part is looked for once, not at every step (a refit's
    /// replay of a run of ageing rows).
    #[inline]
    pub(crate) fn decay_run(&mut self, lam: f64, count: u64) {
        if count == 0 {
            return;
        }
        self.flush();
        for _ in 0..count {
            self.w_sum *= lam;
            self.prior_scale *= lam;
        }
        let crate::sqsum::KishSum { q, s } = &mut self.q_sum;
        if let Some(q) = q.as_mut() {
            match &mut self.q_lo {
                None => (0..count).for_each(|_| crate::sqsum::add(q, s, lam, 0.0)),
                Some(lo) => (0..count).for_each(|_| crate::sqsum::add_pair(q, s, lo, lam, 0.0)),
            }
        }
    }

    /// Age the accumulator over a row it does not learn: [`Self::decay`],
    /// except that a blocked accumulator holds the row as a zero-weight one
    /// instead of flushing its block, so a Gram that skips rows often -- a
    /// target's, under `target_gaps = "own_rows"` (docs/PLAN.md task 81) --
    /// keeps the block's saving. The two are the same numbers: a zero-weight
    /// row moves neither the means nor the co-moments, and ages the weights
    /// by `lam` as `decay` does, by the same products. With no weight to age,
    /// or a `lam` that takes all of it, there is nothing to hold and `decay`
    /// is the answer.
    pub fn skip(&mut self, x: &[f64], lam: f64) {
        self.skip_riding(x, lam, &mut NoRider);
    }

    /// [`Self::skip`] with a [`Rider`], as [`Self::update_riding`].
    pub(crate) fn skip_riding<R: Rider>(&mut self, x: &[f64], lam: f64, rider: &mut R) {
        if self.pending.block_rows > 0 && lam * self.w_sum > 0.0 {
            self.buffer(x, lam, 0.0, rider);
        } else {
            self.flush_riding(rider);
            self.decay(lam);
        }
    }
}

/// Per-target first and second moments, and `Sum w^2`, kept beside a model's
/// cross-moments (docs/ENHANCEMENTS.md E45).
///
/// The cross-moments alone are half of the sufficient statistic: without
/// `E[y]` and `Var[y]` no residual variance, `R^2`, information criterion or
/// standard error can be computed from a saved Gram. These are the other
/// half, in the same [`EwCov`] arithmetic and against the same per-target
/// weight `W_t`, so a target's variance here equals the variance an `ew_cov`
/// over that column would report, to the bit.
///
/// The moments are weighted *means*, `q` is a sum. Every field is per target.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetMoments {
    /// EW mean of `y_t`.
    mean: Vec<f64>,
    /// EW **centered** variance of `y_t`.
    var: Vec<f64>,
    /// `Sum w^2` under `lam^2` decay, per target.
    q: Vec<f64>,
    /// What each mean leaves out: the mean is `mean[t] + mean_lo[t]`
    /// ([`crate::comp`]; docs/PLAN.md task 101). One per target, as `mean`
    /// is.
    mean_lo: Vec<f64>,
    /// Each `q`'s power of 4 ([`crate::sqsum`]: `Q_t = q[t] · 4^s[t]`), so a
    /// target's Kish size is read at weights whose squares leave the doubles,
    /// as the Gram's is (review 584, M11-15). Empty while every power is 0,
    /// and written only where one is not, so a state at ordinary weights
    /// keeps its bytes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    q_scale: Vec<i32>,
    /// What each `q`'s adds left out, at its power of 4
    /// ([`crate::sqsum::add_pair`]), kept only for a window without decay
    /// ([`Self::keep_square_lo`]), whose targets' Kish sizes then keep their
    /// digits past a row far heavier than the window's. In a snapshot, the
    /// low parts at scale 0, kept where it was not decayed. Empty, and not
    /// written, everywhere else.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    q_lo: Vec<f64>,
}

impl TargetMoments {
    /// The bytes the squares' powers of 4 add where none is written yet, as
    /// [`crate::encoded_len`] counts them; 0 once they are.
    pub(crate) fn unwritten_bytes(&self) -> u64 {
        if self.q_scale.is_empty() {
            crate::encoded_len::encoded_len_bound(&vec![1i32; self.q.len()])
        } else {
            0
        }
    }
}

crate::clone_fields!(TargetMoments {
    mean,
    var,
    q,
    mean_lo,
    q_scale,
    q_lo
});

/// A window's snapshot keeps each `Q_t` as a double ([`TargetMoments::decayed`]),
/// so the packed words are the four lists alone, as before the powers were kept.
impl crate::Pack for TargetMoments {
    #[inline]
    fn pack(&self, out: &mut crate::Packer) {
        self.write_decayed(1.0, out);
    }

    #[inline]
    fn unpack(from: &mut crate::Unpacker<'_>) -> Self {
        let mean = crate::Pack::unpack(from);
        let var = crate::Pack::unpack(from);
        let q = crate::Pack::unpack(from);
        let mean_lo = crate::Pack::unpack(from);
        let q_lo = crate::Pack::unpack(from);
        Self {
            mean,
            var,
            q,
            mean_lo,
            q_scale: Vec::new(),
            q_lo,
        }
    }

    #[inline]
    fn unpack_into(&mut self, from: &mut crate::Unpacker<'_>) {
        crate::Pack::unpack_into(&mut self.mean, from);
        crate::Pack::unpack_into(&mut self.var, from);
        crate::Pack::unpack_into(&mut self.q, from);
        crate::Pack::unpack_into(&mut self.mean_lo, from);
        self.q_scale.clear();
        crate::Pack::unpack_into(&mut self.q_lo, from);
    }

    #[inline]
    fn refill(&mut self, from: &mut crate::Unpacker<'_>) {
        crate::Pack::refill(&mut self.mean, from);
        crate::Pack::refill(&mut self.var, from);
        crate::Pack::refill(&mut self.q, from);
        crate::Pack::refill(&mut self.mean_lo, from);
        self.q_scale.clear();
        crate::Pack::refill(&mut self.q_lo, from);
    }
}

impl TargetMoments {
    pub fn new(n_targets: usize) -> Self {
        Self {
            mean: vec![0.0; n_targets],
            var: vec![0.0; n_targets],
            q: vec![0.0; n_targets],
            mean_lo: vec![0.0; n_targets],
            q_scale: Vec::new(),
            q_lo: Vec::new(),
        }
    }

    /// Keep what each target's sum of squared weights' adds leave out from
    /// here on, as [`EwCov::keep_square_lo`].
    pub fn keep_square_lo(&mut self) {
        if self.q_lo.len() != self.q.len() {
            self.q_lo = vec![0.0; self.q.len()];
        }
    }

    /// What target `t`'s sum of squared weights' adds left out, at scale 0:
    /// `None` where none is kept.
    pub(crate) fn q_lo_value(&self, t: usize) -> Option<f64> {
        let lo = *self.q_lo.get(t)?;
        Some(crate::sqsum::value(lo, self.scale_of(t)))
    }

    /// Whether it keeps a low part of each target's sum of squares.
    pub(crate) fn keeps_lo(&self) -> bool {
        !self.q_lo.is_empty()
    }

    /// Whether the low parts are none, or one a target.
    pub(crate) fn lo_fits(&self) -> bool {
        (self.q_lo.is_empty() || self.q_lo.len() == self.q.len())
            && self.q_lo.iter().all(|v| v.is_finite())
    }

    /// Write target `j`'s variance as NaN, for one the window's subtraction
    /// left no digit of ([`crate::gaps::AccView::spreads_lost`]).
    pub(crate) fn lose_var(&mut self, j: usize) {
        self.var[j] = f64::NAN;
    }

    pub fn means(&self) -> &[f64] {
        &self.mean
    }

    pub fn vars(&self) -> &[f64] {
        &self.var
    }

    /// `Sum w^2` per target, each at its own power of 4 ([`Self::q_scales`]).
    pub fn q(&self) -> &[f64] {
        &self.q
    }

    /// Each `q`'s power of 4, 0 where none is kept.
    fn scale_of(&self, t: usize) -> i32 {
        self.q_scale.get(t).copied().unwrap_or(0)
    }

    /// Every power of 4 is one a weight in the doubles makes ([`crate::sqsum`]).
    pub(crate) fn scales_fit(&self) -> bool {
        (self.q_scale.is_empty() || self.q_scale.len() == self.q.len())
            && self.q_scale.iter().all(|&s| crate::sqsum::scale_fits(s))
    }

    /// `Sum w^2` of target `t` as a double: 0 where it is below the doubles.
    pub fn q_value(&self, t: usize) -> f64 {
        crate::sqsum::value(self.q[t], self.scale_of(t))
    }

    /// Kish's effective sample size per target, `W_t^2 / Q_t`, read at each
    /// sum's own scale ([`crate::sqsum::count`]); `None` for a target that
    /// has not seen a weighted row yet.
    pub fn n_kish(&self, target_weights: &[f64]) -> Vec<Option<f64>> {
        self.q
            .iter()
            .zip(target_weights)
            .enumerate()
            .map(|(t, (&q, &w))| crate::sqsum::count(w, q, self.scale_of(t)))
            .collect()
    }

    /// Whether every target holds bitwise identical `Q_t` and scale, so a
    /// uniform weight vector gives every target the same Kish size.
    #[inline]
    pub(crate) fn all_q_equal(&self) -> bool {
        let Some(&q0) = self.q.first() else {
            return false;
        };
        let b0 = q0.to_bits();
        self.q[1..].iter().all(|q| q.to_bits() == b0)
            && (self.q_scale.is_empty() || self.q_scale[1..].iter().all(|&s| s == self.q_scale[0]))
    }

    /// [`Self::n_kish`] of target `t` alone, from its weight `w`: `W_t^2 /
    /// Q_t` at the sum's own scale. A reader of `q` alone, [`Self::q`],
    /// would leave the scale out, which the sum keeps for a weight outside
    /// `[2^-256, 2^256]` and after a decay past the normal doubles, and read
    /// a count off by it (PLAN 657, review 2026-12-05 THY-12: `2e-198` for
    /// 153 rows at a weight of `1e-100`).
    pub fn n_kish_of(&self, t: usize, w: f64) -> Option<f64> {
        crate::sqsum::count(w, self.q[t], self.scale_of(t))
    }

    /// `Q_t ← λ² Q_t + w²` at the sum's own scale.
    #[inline(always)]
    fn add_square(&mut self, t: usize, lam: f64, w: f64) {
        let mut s = self.scale_of(t);
        if self.q_lo.is_empty() {
            crate::sqsum::add(&mut self.q[t], &mut s, lam, w);
        } else {
            s = self.add_square_pair(t, s, lam, w);
        }
        if s != 0 && self.q_scale.is_empty() {
            self.q_scale = vec![0; self.q.len()];
        }
        if let Some(at) = self.q_scale.get_mut(t) {
            *at = s;
        }
    }

    /// [`Self::add_square`] where the sums keep their low parts: out of
    /// line, with the power of 4 in and out by value, so the plain path keeps
    /// it in a register.
    #[cold]
    #[inline(never)]
    fn add_square_pair(&mut self, t: usize, mut s: i32, lam: f64, w: f64) -> i32 {
        match self.q_lo.get_mut(t) {
            None => crate::sqsum::add(&mut self.q[t], &mut s, lam, w),
            Some(lo) => crate::sqsum::add_pair(&mut self.q[t], &mut s, lo, lam, w),
        }
        s
    }

    /// One present target, with the `a` and `b` its cross-moment update
    /// computed from the same `W_t` -- [`EwCov::update`]'s weighted Welford
    /// step, so the variance matches an `ew_cov` over the column to the bit.
    ///
    /// Always inlined: `ewridge`'s accumulator calls it from its per-row and
    /// its blocked path, and at two call sites `#[inline]` left it out of
    /// line, a call per target on every row (task 257's per-row cost).
    #[inline(always)]
    pub fn learn(&mut self, t: usize, y: f64, a: f64, b: f64, lam: f64, w: f64) {
        let d = crate::comp::dev(y, self.mean[t], self.mean_lo[t]);
        let r = crate::comp::resolved(d, y, self.mean[t]);
        self.var[t] = a * self.var[t] + a * b * r * r;
        // A row of weight 0 takes no step (`crate::comp::add` says why).
        if b > 0.0 {
            crate::comp::step_toward(&mut self.mean[t], &mut self.mean_lo[t], y, d, a, b);
        }
        self.add_square(t, lam, w);
    }

    /// The moments as a window's snapshot holds them (docs/PLAN.md task 136):
    /// decayed by `lam` to the row the snapshot precedes, so `Q_t` by `lam²`
    /// while a mean and a variance do not decay. The means' low parts come
    /// too, since the truncation reads the two means' difference as the
    /// pairs': from the doubles alone it was off by a rounding step of the
    /// level, which at 1e8 left a held target a variance of 2.5e-9 (review
    /// 2026-10-05, CB2).
    pub(crate) fn decayed(&self, lam: f64) -> Self {
        Self {
            mean: self.mean.clone(),
            var: self.var.clone(),
            q: (0..self.q.len())
                .map(|t| self.q_value(t) * lam * lam)
                .collect(),
            mean_lo: self.mean_lo.clone(),
            q_scale: Vec::new(),
            q_lo: if lam == 1.0 {
                (0..self.q_lo.len())
                    .filter_map(|t| self.q_lo_value(t))
                    .collect()
            } else {
                Vec::new()
            },
        }
    }

    /// [`Self::decayed`]'s words, as [`crate::Pack`] writes them, straight
    /// from these: a window's view of its snapshot ([`crate::Offer`]).
    pub(crate) fn write_decayed(&self, lam: f64, out: &mut crate::Packer) {
        out.dim(self.mean.len());
        out.f64s(&self.mean);
        out.dim(self.var.len());
        out.f64s(&self.var);
        out.dim(self.q.len());
        for t in 0..self.q.len() {
            out.f64(self.q_value(t) * lam * lam);
        }
        out.dim(self.mean_lo.len());
        out.f64s(&self.mean_lo);
        let n = if lam == 1.0 { self.q_lo.len() } else { 0 };
        out.dim(n);
        for t in 0..n {
            out.f64(crate::sqsum::value(self.q_lo[t], self.scale_of(t)));
        }
    }

    /// The bytes [`Self::write_decayed`]'s low parts take, as a snapshot's
    /// footprint counts them.
    pub(crate) fn lo_bytes(&self, lam: f64) -> usize {
        if lam == 1.0 {
            std::mem::size_of_val(self.q_lo.as_slice())
        } else {
            0
        }
    }

    /// What each mean leaves out ([`crate::comp`]), one per target. For a
    /// snapshot's footprint.
    pub(crate) fn means_lo(&self) -> &[f64] {
        &self.mean_lo
    }

    /// The moments over the rows inside a window: these, less the snapshot
    /// `old` taken `f` of decay ago, per target by the pooling identity the
    /// Grams are truncated by ([`crate::truncated`]). `per[t]` is the
    /// target's `(ratio, g) = (W_u/W_R, W/W_R)` from its weights, or `None`
    /// when no row of it is left in the window, where the moments are NaN
    /// and `Q_t` 0:
    ///
    /// ```text
    /// m_R = m − ratio·d,   v_R = g·v − ratio·v_u − ratio·g·d²,   Q_R = Q − f²·Q_u,
    /// d = m_u − m          (the two means as pairs, `hi + lo`)
    /// ```
    ///
    /// With `crate::truncated`'s floor: a variance no larger than the
    /// rounding of the terms it is formed from, `64 ε (g·v + ratio·v_u)`,
    /// carries no digit of the window's spread and is 0, so a target held at
    /// one value over the window reads none (review 2026-10-05, CB2), and
    /// below the normal range 64 steps of `2⁻¹⁰⁷⁴` instead
    /// (`crate::window::rounding_floor`; docs/PLAN.md task 273). The
    /// Grams' other guard, a run that says a slot held one value since a
    /// row inside the window, has no target-side twin: the targets keep no
    /// runs. A `Q_R` within `64 ε` of `Q` keeps no digit (review
    /// 2026-10-05, CE6b): there `counts(t)`, the window's weight of the
    /// target and its count of rows where the caller keeps one, gives the
    /// sum whose Kish size is that count, and with none it is 0, so no Kish
    /// size is read from it (`crate::sqsum::window_sum`; PLAN 778).
    #[cfg(test)]
    pub(crate) fn truncated(&self, old: &Self, f: f64, per: &[Option<(f64, f64)>]) -> Self {
        let mut out = Self {
            mean: Vec::new(),
            var: Vec::new(),
            q: Vec::new(),
            mean_lo: Vec::new(),
            q_scale: Vec::new(),
            q_lo: Vec::new(),
        };
        self.truncated_into(old, f, per, |_| None, &mut out);
        out
    }

    /// `out` as a window that holds none of `n` targets' rows reads them:
    /// each mean and variance NaN, each Kish sum and low part 0, written
    /// over in place.
    pub(crate) fn empty_into(out: &mut Self, n: usize) {
        for (v, x) in [
            (&mut out.mean, f64::NAN),
            (&mut out.var, f64::NAN),
            (&mut out.q, 0.0),
            (&mut out.mean_lo, 0.0),
        ] {
            v.clear();
            v.resize(n, x);
        }
        out.q_scale.clear();
        out.q_lo.clear();
    }

    /// [`Self::truncated`] into `out`, written over in place.
    pub(crate) fn truncated_into(
        &self,
        old: &Self,
        f: f64,
        per: &[Option<(f64, f64)>],
        counts: impl Fn(usize) -> Option<(f64, f64)>,
        out: &mut Self,
    ) {
        Self::empty_into(out, self.mean.len());
        for (t, p) in per.iter().enumerate() {
            let Some((ratio, g)) = *p else { continue };
            let (lo, lo_old) = (self.mean_lo[t], old.mean_lo[t]);
            let d = (old.mean[t] - self.mean[t]) + (lo_old - lo);
            out.mean[t] = self.mean[t] + (lo - ratio * d);
            // Rounding below zero is zero, and a NaN stays one: `max(0.0)`
            // read it as a target with no spread (review round 4, CB7).
            let var = crate::solve::clamp_rounding(
                g * self.var[t] - ratio * old.var[t] - ratio * g * d * d,
            );
            let terms = g * self.var[t] + ratio * old.var[t];
            out.var[t] = if var <= crate::window::rounding_floor(terms) {
                0.0
            } else {
                var
            };
            // And a Kish sum, from the pairs without decay, that keeps no
            // digit is the sum whose size is the window's count of the
            // target's rows, or 0, so `Self::n_kish` reports no size, where
            // there is no count (`crate::truncated`; review 2026-10-05,
            // CE6b; PLAN 778).
            let live = self.q_value(t);
            let rows = counts(t).map(|(_, n)| n as u64);
            let (q, keeps) = crate::sqsum::window_q(
                live,
                self.q_lo_value(t),
                old.q_value(t),
                old.q_lo_value(t),
                f,
                rows,
            );
            out.q[t] = if keeps {
                q
            } else {
                match counts(t) {
                    Some((w, n)) if n > 0.0 => w * w / n,
                    _ => 0.0,
                }
            };
        }
    }

    /// A row where this target is null: time passes for its weight, and
    /// `Q_t` decays with the square of it, as in [`EwCov::decay`].
    #[inline]
    pub fn age(&mut self, t: usize, lam: f64) {
        self.add_square(t, lam, 0.0);
    }

    /// Mix toward another set of moments with the shares the caller mixes
    /// co-moments by (`a + b == 1`), leaving `Q` as it is; see
    /// `EwRidge::blend_toward_long_run`. Centred second moments are not
    /// additive across differing means; the mixture is the centred identity
    /// `var = a·var + b·var' + a·b·(m - m')²`, as the co-moments' is, and needs
    /// nothing the size of `m²`. It went through the raw moment `var + m²` and
    /// re-centred, which at a level of `1e8` leaves a unit variance at 0, 2 or
    /// 4 -- whatever the two rounded terms happened to differ by (review
    /// 2026-09-12, C16).
    pub fn blend(&mut self, other: &Self, t: usize, a: f64, b: f64) {
        let d = self.mean[t] - other.mean[t];
        self.var[t] = a * self.var[t] + b * other.var[t] + a * b * d * d;
        self.mean[t] = a * self.mean[t] + b * other.mean[t];
        self.mean_lo[t] = 0.0;
        // `Q` stays this side's, as the weight does: the blend mixes what the
        // moments say, not how much evidence stands behind them (docs/PLAN.md
        // task 145). Summed as a union of two row sets it would count every
        // row twice, since the twins see the *same* rows; kept, a blend of a
        // state with itself is the identity, as it is for the means and the
        // co-moments.
    }
}

/// Partial correlation between columns `i` and `j` controlling for every other
/// column, read off a precision matrix `P` (row-major `k*k`, as
/// [`EwCov::precision`] returns it): `−P_ij / sqrt(P_ii · P_jj)`.
pub fn partial_corr(precision: &[f64], k: usize, i: usize, j: usize) -> f64 {
    let p = precision;
    let (pij, pii, pjj) = (p[i * k + j], p[i * k + i], p[j * k + j]);
    // `sqrt(pii) * sqrt(pjj)`, not `sqrt(pii * pjj)`: the product overflows
    // at 1e154 and underflows at 1e-154 where the factors are fine.
    let d = pii.sqrt() * pjj.sqrt();
    if d > 0.0 {
        (-pij / d).clamp(-1.0, 1.0)
    } else {
        f64::NAN
    }
}

/// The correlation of a pair from its co-moment and its two standard
/// deviations, clamped to `[-1, 1]`: NaN where the denominator is not
/// positive. The quotient is taken whatever the denominator is and chosen
/// after, which is the same number as dividing only where it is positive:
/// a branch kept the divides one at a time, where this form lets the
/// compiler take two at once.
#[inline(always)]
fn correlation(cij: f64, si: f64, sj: f64) -> f64 {
    let d = si * sj;
    let r = (cij / d).clamp(-1.0, 1.0);
    if d > 0.0 { r } else { f64::NAN }
}

/// [`partial_corr`] of every pair `i < j`, row by row, into `dst`, which holds
/// `k(k-1)/2`; `sqrt_diag` is scratch. The same numbers in the same order as
/// the pair-at-a-time form: the diagonal's square roots taken once, not twice
/// a pair, and each row of `P` read along its length, the quotient taken as
/// [`correlation`] takes it.
fn partial_corrs_into(precision: &[f64], k: usize, dst: &mut [f64], sqrt_diag: &mut Vec<f64>) {
    sqrt_diag.clear();
    sqrt_diag.extend((0..k).map(|i| precision[i * k + i].sqrt()));
    let mut dst = dst;
    for (i, &si) in sqrt_diag.iter().enumerate() {
        let (row, rest) = dst.split_at_mut(k - 1 - i);
        dst = rest;
        let p_row = &precision[i * k + i + 1..(i + 1) * k];
        for ((o, &pij), &sj) in row.iter_mut().zip(p_row).zip(&sqrt_diag[i + 1..]) {
            *o = correlation(-pij, si, sj);
        }
    }
}

/// The lagged cross-correlations `C_l[a,b] / (std[a]·std[b])`, not clamped,
/// into `dst`: `lags` holds the lags' `k × k` matrices one after the next,
/// row-major, and `dst` is laid out as they are, so each row is read and
/// written along its length. NaN where the denominator is not positive,
/// the quotient taken whatever it is and chosen after, as [`correlation`].
fn lag_corrs_into(lags: &[f64], std: &[f64], k: usize, dst: &mut [f64]) {
    if k == 0 {
        return;
    }
    for (out, c) in dst.chunks_exact_mut(k * k).zip(lags.chunks_exact(k * k)) {
        for ((out, c), &sa) in out.chunks_exact_mut(k).zip(c.chunks_exact(k)).zip(std) {
            for ((o, &cab), &sb) in out.iter_mut().zip(c).zip(std) {
                let d = sa * sb;
                let r = cab / d;
                *o = if d > 0.0 { r } else { f64::NAN };
            }
        }
    }
}

/// Which statistics an [`EwCovModel`] emits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EwCovStat {
    /// EW mean of each column.
    Mean,
    /// EW variance of each column (centered).
    Var,
    /// EW standard deviation of each column.
    Std,
    /// Centered covariance for each unordered pair `i < j`.
    Cov,
    /// Uncentered second moment `E_w[x_i x_j] = C_ij + m_i m_j` (divisor `W`,
    /// regardless of `bias`) for every upper-triangle pair `i <= j`, including
    /// the diagonal `i == j`: `k(k + 1)/2` slots (docs/PLAN.md task 517).
    RawCov,
    /// Pearson correlation for each unordered pair `i < j`.
    Corr,
    /// Partial correlation for each unordered pair, controlling for every other
    /// column. Needs `precision_prior`.
    PartialCorr,
    /// Mahalanobis distance of the row from the decayed history,
    /// `sqrt((x − μ)ᵀ (C + s·prior·I)⁻¹ (x − μ))`, read before the row is
    /// learned (docs/ENHANCEMENTS.md E37). One slot. Needs `precision_prior`.
    Mahal,
    /// Out-of-sample Gaussian log-density
    /// `-0.5 * (k ln(2π) + ln|S| + (x − μ)ᵀ S⁻¹ (x − μ))` with
    /// `S = c (C + s·prior·I)`, read before the row is learned
    /// (docs/PLAN.md task 517). One slot. Needs `precision_prior`.
    Loglik,
    /// Lagged cross-correlation `C_ℓ[a,b] / √(C₀[a,a]·C₀[b,b])` for every
    /// lag and **ordered** pair, the auto terms included: `k²` slots a lag
    /// (docs/ENHANCEMENTS.md E56). The matrix is not symmetric for `ℓ > 0`
    /// -- `a` leading `b` is not `b` leading `a` -- which is why both
    /// orientations are emitted. Needs `lags`.
    LagCorr,
    /// The shrinkage intensity `s` the second moments were shrunk by this
    /// row, in `[0, 1]` ([`EwCovCfg::shrinkage`]). One slot. Needs
    /// `shrinkage`.
    Shrinkage,
}

#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct EwCovCfg {
    pub n_features: usize,
    pub decay: crate::Decay,
    /// Statistics to emit per row, in this order. Empty is legal and means
    /// **accumulate only** (docs/ENHANCEMENTS.md E43): the model learns the
    /// same moments, emits nothing but `n_eff`, and its value is its state
    /// — the Gram read back through [`EwCovModel::cov`], or the PCA and
    /// Mahalanobis slots below, which do not need a statistic in this list.
    pub stats: Vec<EwCovStat>,
    pub min_weight: f64,
    /// Polars' `bias` (its `ewm_var`, `ewm_std`), with its default:
    /// `false` multiplies every second moment the model reports by
    /// [`EwCov::unbiased_factor`], `c = W² / (W² − Σw²)`, the unbiased form
    /// under unequal weights; `true` reports the weighted means as kept.
    /// The co-moments and the ridge on them are scaled together, `c·(C +
    /// s·prior·I)`, so `var`, `std`, `cov` and the components' variances
    /// move with `c`, `mahal` with `1/√c`, and the correlations --
    /// `corr`, `partial_corr`, `lag_corr`, the components' shares --
    /// not at all. The state is the same either way.
    #[serde(default)]
    pub bias: bool,
    /// Prior for the precision matrix `(C + s·prior·I)⁻¹`. Required by
    /// [`EwCovStat::PartialCorr`] and [`EwCovStat::Mahal`], its consumers.
    #[serde(default)]
    pub precision_prior: Option<f64>,
    /// Quantile levels of the past Mahalanobis scores, one slot each
    /// (`mahal_q<p>`): a threshold for [`EwCovStat::Mahal`] from its own
    /// history rather than from a χ² table, exponentially weighted at the
    /// model's decay ([`crate::EwQuantile`], docs/PLAN.md task 146). Needs
    /// `Mahal` in `stats`.
    #[serde(default)]
    pub mahal_quantiles: Vec<f64>,
    /// Number of principal components to track, `0` for none
    /// (docs/ENHANCEMENTS.md E38). Each component adds `k + 3` slots: its
    /// variance, its share of the total, its `k` loadings and the row's score.
    #[serde(default)]
    pub pca: usize,
    /// Clock units between refreshes of the components, as `solve_every`
    /// is the regressions' (docs/PLAN.md task 161): `0` refreshes on every
    /// row, and `inf` never by the clock, leaving `max_rows_between_pca`
    /// the cadence. The clock is the one the model is stepped on, so a gap
    /// capped at `gap_cap` counts as the cap, a row of weight zero advances
    /// it, and without a clock column it is the row index; it is measured
    /// from the last refresh on the rows' stamps, the decayed clock held
    /// exactly, where the caller hands them (task 180). Between
    /// refreshes the loadings are frozen, so a row's scores do not depend
    /// on how the stream was chunked. Infinite under a row cap alone, which
    /// a JSON export writes as a tag (`crate::humanfloat`), where serde_json
    /// would write null and not read it back.
    #[serde(default, with = "crate::humanfloat::f64_or_tag")]
    pub pca_every: f64,
    /// At most this many rows between refreshes, as `max_rows_between_solves`
    /// is the regressions': counted on every row the model is stepped with,
    /// rows of weight zero included -- the cadence rule the window's
    /// snapshots keep (review 2026-09-26, C7; review 2026-10-05, CB3).
    /// `u32::MAX` for none; `0` or `1` refreshes on every row. Whichever of
    /// the two comes first refreshes.
    #[serde(default = "no_row_cap")]
    pub max_rows_between_pca: u32,
    /// Lags to accumulate cross-moments at, in output order
    /// (docs/ENHANCEMENTS.md E56): strictly increasing and `>= 1`. Empty for
    /// none, which is what every accumulator did before task 48 -- so a
    /// state written then still loads, with no ring.
    #[serde(default)]
    pub lags: Vec<usize>,
    /// Clock units of history the statistics are computed from, with a *hard*
    /// cutoff: a row older than this contributes nothing at all, where the
    /// exponential weight alone would leave `0.5^(age/half_life)` of it
    /// (docs/PLAN.md §13). Inside the window the weights are still
    /// exponential -- this is not a flat window. Absent for the ordinary
    /// accumulator, which is what every state written before task 63 has.
    ///
    /// Written even when absent (as nil), as `window_every` is; the row cap
    /// skips when absent ([`EwCovCfg`]'s `Serialize`).
    #[serde(default)]
    pub window: Option<f64>,
    /// Clock units between the snapshots the window is computed from, as
    /// `solve_every` is between a regression's solves (docs/PLAN.md task
    /// 162): `0` snapshots every row. With `max_rows_between_snapshots`
    /// too, whichever comes first; with neither, every row, which puts the
    /// boundary as close to `window` as the data allows. A coarser cadence
    /// divides the memory and moves the boundary *inward*: under a clock
    /// spacing the effective window is in `[window - window_every, window]`
    /// in clock units, exactly -- never longer than asked. The clock is the
    /// one the model is stepped on, so a gap capped at `gap_cap` counts as
    /// the cap.
    #[serde(default)]
    pub window_every: Option<f64>,
    /// At most this many rows between the window's snapshots, counted on
    /// every row the model is stepped with, rows of weight zero included;
    /// `1` is every row, and `0` is refused (docs/PLAN.md task 196).
    ///
    /// Skipped when absent and nothing follows it, as before shrinkage
    /// existed; written as nil when `shrinkage` follows it, so the compact
    /// encoding's positions hold ([`EwCovCfg`]'s `Serialize`).
    #[serde(default)]
    pub max_rows_between_snapshots: Option<usize>,
    /// Shrink every second moment toward a target, `(1 − s) S + s T`:
    /// `var`, `std`, `cov`, `corr`, `partial_corr`, `mahal` and the
    /// components read the shrunk matrix, and `"shrinkage"` in `stats`
    /// emits `s` ([`crate::Shrinkage`]). Absent for none, every output and
    /// every state byte as without it. Skipped when absent.
    ///
    /// The state adds Kish's size, 8 bytes, and under Ledoit and Wolf's
    /// intensity the rows' fourth moments, `8 (p + 1)` bytes; a given target
    /// is `8 p (p + 1) / 2` bytes of the cfg. A row reads the shrunk matrix
    /// from a kept copy. Measured on one thread of a Linux x86-64 VM
    /// (release, `mean`, `std` and `corr`, the best of 8 alternating rounds):
    /// at `p = 5`, 70.4 ns a row without shrinkage, 1.20 times that with a fixed intensity, 1.32 with OAS and 1.84 with Ledoit and Wolf's; at `p = 20`, 278.3 ns, and 1.28, 1.36 and 1.94 times it.
    #[serde(default)]
    pub shrinkage: Option<crate::Shrinkage>,
}

impl Serialize for EwCovCfg {
    /// The derived layout, field for field, except at the tail: the row cap
    /// and the shrinkage each skip when absent, and the row cap is written
    /// as nil when the shrinkage follows it. That nil kept the retired
    /// positional encoding's slots; a state is read by name now, where a
    /// skip moves nothing (`crates/rheon-core/tests/state_encoding.rs`), and
    /// the nil stays because it sets the bytes saved states hold. Without
    /// shrinkage the bytes are the ones the derive wrote before it.
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(rename = "EwCovCfg")]
        struct Out<'a> {
            n_features: usize,
            decay: &'a crate::Decay,
            stats: &'a [EwCovStat],
            min_weight: f64,
            bias: bool,
            precision_prior: Option<f64>,
            mahal_quantiles: &'a [f64],
            pca: usize,
            #[serde(with = "crate::humanfloat::f64_or_tag")]
            pca_every: f64,
            max_rows_between_pca: u32,
            lags: &'a [usize],
            window: Option<f64>,
            window_every: Option<f64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            max_rows_between_snapshots: Option<Option<usize>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            shrinkage: Option<&'a crate::Shrinkage>,
        }
        let EwCovCfg {
            n_features,
            decay,
            stats,
            min_weight,
            bias,
            precision_prior,
            mahal_quantiles,
            pca,
            pca_every,
            max_rows_between_pca,
            lags,
            window,
            window_every,
            max_rows_between_snapshots,
            shrinkage,
        } = self;
        Out {
            n_features: *n_features,
            decay,
            stats,
            min_weight: *min_weight,
            bias: *bias,
            precision_prior: *precision_prior,
            mahal_quantiles,
            pca: *pca,
            pca_every: *pca_every,
            max_rows_between_pca: *max_rows_between_pca,
            lags,
            window: *window,
            window_every: *window_every,
            max_rows_between_snapshots: (max_rows_between_snapshots.is_some()
                || shrinkage.is_some())
            .then_some(*max_rows_between_snapshots),
            shrinkage: shrinkage.as_ref(),
        }
        .serialize(ser)
    }
}

/// No row cap on the components' refreshes (`max_rows_between_pca`).
fn no_row_cap() -> u32 {
    u32::MAX
}

impl EwCovCfg {
    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("ew_cov: {e}")));
        if self.n_features == 0 {
            no.refuse(
                "ew_cov: the model needs at least one feature, but it has none. Name at least one \
                 column in features.",
            );
        }
        no.stop_here()?;
        // A NaN `min_weight` is never reached, and a negative one is no
        // floor; `inf` never reports, which is legal (review round 5, C6).
        if self.min_weight.is_nan() || self.min_weight < 0.0 {
            no.refuse(format!(
                "ew_cov: min_weight must be at least 0, but it is {}. Set min_weight to 0, or to \
                 a positive weight.",
                self.min_weight
            ));
        }
        let pairwise: Vec<&str> = [
            (EwCovStat::Cov, "cov"),
            (EwCovStat::Corr, "corr"),
            (EwCovStat::PartialCorr, "partial_corr"),
        ]
        .into_iter()
        .filter(|(s, _)| self.stats.contains(s))
        .map(|(_, name)| name)
        .collect();
        if self.n_features < 2 && !pairwise.is_empty() {
            let listed = crate::model::listed(
                &pairwise
                    .iter()
                    .map(|s| format!("\"{s}\""))
                    .collect::<Vec<_>>(),
            );
            no.refuse(format!(
                "ew_cov: stats lists {listed}, which {} two features, but the model has {}. \
                 Name at least two columns in features, or leave {listed} out of stats.",
                if pairwise.len() == 1 {
                    "compares"
                } else {
                    "compare"
                },
                if self.n_features == 1 { "one" } else { "none" },
            ));
        }
        if self.stats.contains(&EwCovStat::PartialCorr) && self.precision_prior.is_none() {
            no.refuse(
                "ew_cov: \"partial_corr\" in stats needs precision_prior, but it is not set: the \
                 partial correlations are read from the precision matrix it regularizes. Set \
                 precision_prior, such as 1e-6, or leave \"partial_corr\" out of stats.",
            );
        }
        if self.stats.contains(&EwCovStat::Mahal) && self.precision_prior.is_none() {
            no.refuse(
                "ew_cov: \"mahal\" in stats needs precision_prior, but it is not set: the \
                 covariances cannot be inverted until more rows than features have been \
                 learned. Set precision_prior, such as 1e-6, or leave \"mahal\" out of stats.",
            );
        }
        if self.stats.contains(&EwCovStat::Loglik) && self.precision_prior.is_none() {
            no.refuse(
                "ew_cov: \"loglik\" in stats needs precision_prior, but it is not set: the \
                 Gaussian log-likelihood inverts the regularized covariance matrix. Set \
                 precision_prior, such as 1e-6, or leave \"loglik\" out of stats.",
            );
        }
        if !self.mahal_quantiles.is_empty() && !self.stats.contains(&EwCovStat::Mahal) {
            no.refuse(
                "ew_cov: mahal_quantiles needs \"mahal\" in stats, but stats does not list it. \
                 Add \"mahal\" to stats, or leave out mahal_quantiles.",
            );
        }
        if let Some(w) = self.window {
            if !w.is_finite() || w <= 0.0 {
                no.refuse(format!(
                    "ew_cov: window_size must be finite and above 0, but it is {w}. Set \
                     window_size to the age, in clock units, past which a row counts for \
                     nothing, or leave it out for no hard window."
                ));
            }
            if !self.lags.is_empty() {
                no.refuse(
                    "ew_cov: window_size and lags cannot both be set: the hard window does not \
                     cut the lagged co-moments, so the lagged correlations would read rows it has \
                     dropped. \
                     Leave out window_size, or lags.",
                );
            }
            if !self.mahal_quantiles.is_empty() {
                no.refuse(
                    "ew_cov: window_size and mahal_quantiles cannot both be set: the quantiles \
                     run over every distance since the first row, not only those inside the hard \
                     window. Leave out window_size, or mahal_quantiles.",
                );
            }
        }
        no.take(crate::window::check_cadence(
            "ew_cov",
            self.window,
            self.window_every,
            self.max_rows_between_snapshots,
        ));
        if self.stats.contains(&EwCovStat::LagCorr) && self.lags.is_empty() {
            no.refuse(
                "ew_cov: \"lag_corr\" in stats needs lags, but lags is not set. Set lags to the \
                 lags to report, such as [1, 2, 5], or leave \"lag_corr\" out of stats.",
            );
        }
        if !self.lags.is_empty() {
            // The list's own rules live with the accumulator, so the CLI and
            // the bank get one message; checked without building it, whose
            // ring reserves `max(lags)` rows (a `restore` runs this).
            // Each line its own problem, each named by the model.
            no.take(crate::EwLagCov::check_lags(&self.lags).map_err(|e| {
                e.lines()
                    .map(|l| format!("ew_cov: {l}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            }));
        }
        let bad: Vec<String> = self
            .mahal_quantiles
            .iter()
            .filter(|q| !(**q > 0.0 && **q < 1.0))
            .map(|q| q.to_string())
            .collect();
        if !bad.is_empty() {
            let listed = match bad.split_last() {
                Some((last, rest)) if !rest.is_empty() => format!("{} and {last}", rest.join(", ")),
                _ => bad.join(""),
            };
            no.refuse(format!(
                "ew_cov: mahal_quantiles must each be above 0 and below 1, but {listed} {}. Set \
                 each to a level above 0 and below 1, such as 0.99.",
                if bad.len() == 1 { "is not" } else { "are not" }
            ));
        }
        if self.pca > self.n_features {
            no.refuse(format!(
                "ew_cov: pca must be at most the number of features ({}), but it is {}. Set pca \
                 to {} or fewer components.",
                self.n_features, self.pca, self.n_features
            ));
        }
        // With `pca` or without: a cadence below 0 is no cadence, and the
        // spec refuses one either way.
        if let Some(sh) = &self.shrinkage {
            no.take(sh.validate("ew_cov", self.n_features));
            if self.window.is_some() && sh.needs_fourth() {
                no.refuse(
                    "ew_cov: window_size and shrinkage \"ledoit_wolf\" cannot both be set yet: \
                     the window does not cut the rows' fourth moments the intensity reads. Use \
                     shrinkage \"oas\" or a fixed intensity under a window, or leave out \
                     window_size.",
                );
            }
        } else if self.stats.contains(&EwCovStat::Shrinkage) {
            no.refuse(
                "ew_cov: \"shrinkage\" in stats needs shrinkage, but it is not set. Set \
                 shrinkage to \"ledoit_wolf\", \"oas\" or a fixed intensity, or leave \
                 \"shrinkage\" out of stats.",
            );
        }
        if self.pca_every.is_nan() || self.pca_every < 0.0 {
            no.refuse(format!(
                "ew_cov: pca_every must be at least 0 clock units, but it is {}. Set pca_every to \
                 0 to refresh the components on every row, or to a positive number of clock \
                 units.",
                self.pca_every
            ));
        }
        no.finish()
    }

    /// Number of output slots, in emission order: the statistics, then the
    /// Mahalanobis quantiles, then `k + 3` per principal component.
    pub fn n_outputs(&self) -> usize {
        let k = self.n_features;
        let stats: usize = self.stats.iter().map(|s| self.width(s)).sum();
        stats + self.mahal_quantiles.len() + self.pca * (k + 3)
    }

    /// The slots one statistic occupies. One home for the arithmetic, read by
    /// `n_outputs` and by the step that finds the `mahal` slot for the
    /// quantile estimators; that step once had a copy of its own which counted
    /// `lag_corr` as `k(k-1)/2` slots, so beside a `lag_corr` the quantiles were
    /// fed a lagged correlation instead of the distance (review 2026-09-12,
    /// C15).
    pub fn width(&self, stat: &EwCovStat) -> usize {
        let k = self.n_features;
        match stat {
            EwCovStat::Mean | EwCovStat::Var | EwCovStat::Std => k,
            EwCovStat::Cov | EwCovStat::Corr | EwCovStat::PartialCorr => k * (k - 1) / 2,
            EwCovStat::RawCov => k * (k + 1) / 2,
            EwCovStat::Mahal | EwCovStat::Loglik | EwCovStat::Shrinkage => 1,
            // Both orientations and the auto terms: the lagged matrix is
            // not symmetric.
            EwCovStat::LagCorr => self.lags.len() * k * k,
        }
    }
}

/// The frozen principal components between two refreshes
/// (docs/ENHANCEMENTS.md E38): the top `r` eigenpairs of the centred
/// co-moment matrix, largest first. An eigenvector's sign is arbitrary, so
/// each loading vector is signed for continuity with the previous refresh
/// (`v_new · v_old >= 0`); the first refresh makes its largest-magnitude
/// entry positive. Continuity is what keeps a score series from flipping
/// sign between two rows when two loadings of nearly equal size trade
/// places as the largest.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Pca {
    /// Eigenvalues, descending: the variance along each component.
    pub eig: Vec<f64>,
    /// The trace of the co-moments, the total variance the shares are of.
    pub trace: f64,
    /// Loadings, row-major `r * k`: row `j` is component `j`'s unit vector.
    pub loadings: Vec<f64>,
}

impl Pca {
    /// The top `r` components of the symmetric matrix `c` (row-major `k*k`)
    /// by `faer`'s self-adjoint eigensolver, which is deterministic, signed
    /// for continuity with `prev` when it has the component. `None` when
    /// `c` has a non-finite entry or the decomposition fails.
    pub fn of(c: &[f64], k: usize, r: usize, prev: Option<&Pca>) -> Option<Self> {
        use faer::prelude::*;
        if r == 0 || r > k || c.len() != k * k || c.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mat = Mat::from_fn(k, k, |i, j| c[i * k + j]);
        // At a fixed degree: faer's own call follows the pool's size in its last
        // bits (`crate::solve::self_adjoint_eigen`, docs/PLAN.md task 231).
        let (s, u) = crate::solve::self_adjoint_eigen(mat.as_ref())?;
        // Eigenvalues come nondecreasing; take the last `r`, largest first.
        let mut eig = Vec::with_capacity(r);
        let mut loadings = Vec::with_capacity(r * k);
        for j in 0..r {
            let col = k - 1 - j;
            eig.push(s[col]);
            let v: Vec<f64> = (0..k).map(|i| u[(i, col)]).collect();
            let along_prev = prev
                .filter(|p| p.r() > j && p.loadings.len() == p.r() * k)
                .map(|p| {
                    p.loadings[j * k..(j + 1) * k]
                        .iter()
                        .zip(&v)
                        .fold(0.0, |acc, (a, b)| acc + a * b)
                });
            let sign = match along_prev {
                Some(d) if d != 0.0 => {
                    if d < 0.0 {
                        -1.0
                    } else {
                        1.0
                    }
                }
                // No predecessor (or one exactly orthogonal): the
                // largest-magnitude entry, the first on a tie, is positive.
                _ => {
                    let mut lead = 0;
                    for (i, vi) in v.iter().enumerate() {
                        if vi.abs() > v[lead].abs() {
                            lead = i;
                        }
                    }
                    if v[lead] < 0.0 { -1.0 } else { 1.0 }
                }
            };
            loadings.extend(v.iter().map(|vi| sign * vi));
        }
        let trace = (0..k).map(|i| c[i * k + i]).sum();
        let out = Self {
            eig,
            trace,
            loadings,
        };
        (out.eig.iter().all(|v| v.is_finite()) && out.loadings.iter().all(|v| v.is_finite()))
            .then_some(out)
    }

    pub fn r(&self) -> usize {
        self.eig.len()
    }

    /// The components of `scale` times the matrix: each variance and the
    /// trace multiplied by it, and the loadings, unit vectors, as they are.
    #[must_use]
    pub fn scaled(mut self, scale: f64) -> Self {
        for e in &mut self.eig {
            *e *= scale;
        }
        self.trace *= scale;
        self
    }
}

/// [`EwCov`] exposed as a model in its own right (docs/PLAN.md §4.7), so EW
/// means, variances, covariances and correlations are available as outputs
/// without fitting a regression. Replaces pure-Polars pairwise EW correlations,
/// which cost O(k²) passes; this is one O(k²) update per row.
///
/// It has no targets: every column is a "feature", and the statistics are
/// reported from the state *before* each row, like every prediction here.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct EwCovModel {
    cfg: EwCovCfg,
    cov: EwCov,
    /// The sketch of the past Mahalanobis scores, every level from one;
    /// `None` without levels.
    mahal_q: Option<crate::EwQuantile>,
    /// The components in force, refreshed every `pca_every` clock units or
    /// every `max_rows_between_pca` rows, whichever comes first.
    #[serde(default)]
    pca: Option<Pca>,
    /// Rows stepped since the last refresh, rows of weight zero included.
    #[serde(default)]
    rows_since_pca: usize,
    /// Where `pca_every`'s clock stands (docs/PLAN.md task 161): the stamp
    /// of the last refresh, the decayed clock held exactly (task 180).
    since_pca: Since,
    /// Lagged cross-moments, when the spec asks for lags (E56). Written as
    /// `nil` when absent, as every state saved since schema 11 holds it: the
    /// nil kept the retired positional encoding's slots (review 2026-09-18,
    /// B6), and a state is read by name now.
    #[serde(default)]
    lag: Option<crate::EwLagCov>,
    /// The hard-cutoff window, when the spec asks for one (docs/PLAN.md §13).
    /// Absent otherwise, so an ordinary accumulator writes the bytes it
    /// always did and a state written before task 63 loads unchanged.
    /// Written as nil when absent and `shrink` follows it (the
    /// `Serialize` below).
    #[serde(default)]
    win: Option<Windowed>,
    /// What the shrinkage reads beside the moments ([`crate::ShrinkState`]),
    /// when the spec asks for shrinkage (docs/PLAN.md task 511). Absent
    /// otherwise and skipped, so a model without it writes the bytes it
    /// did before shrinkage existed.
    #[serde(default)]
    shrink: Option<crate::ShrinkState>,
    /// The features' standard deviations a row's correlations divide by,
    /// kept so a step allocates nothing (task 270, M-4): not state, and
    /// written nowhere, so neither encoding changes.
    #[serde(skip)]
    std: Scratch,
    /// The window's moments a row's statistics are read from, kept and
    /// written over from row to row ([`crate::window::KeptView`]): formed
    /// afresh, the accumulator's copy and the subtraction's four vectors
    /// were all 11 of a windowed row's allocations at four features. Not
    /// state, as `std`.
    #[serde(skip)]
    view: crate::window::Kept<crate::window::KeptView>,
    /// Precomputed bitmask of whether `cfg.stats` contains `PartialCorr` or
    /// `Loglik`, avoiding two linear scans of `cfg.stats` on every row.
    /// Zero when not yet initialized (raw serde bypass falls back safely).
    #[serde(skip)]
    stats_mask: StatsMask,
    /// The shrunk moments a row's statistics are read from, written over
    /// from row to row, and the fourth moments' scratch. Not state.
    #[serde(skip)]
    shrunk: crate::window::Kept<ShrunkWork>,
    /// The next step reads the model as it stands
    /// ([`crate::OnlineModel::hold_settle`]): not state.
    #[serde(skip)]
    settle_held: bool,
    /// Cached `cfg.decay.factor(d_clock)` for up to 4 recent clock steps.
    #[serde(skip)]
    decay_cache: crate::shrink::ExpCache,
    /// Whether the default `min_weight` floor reads Kish's size of the rows
    /// the statistics are read from ([`crate::OnlineModel::min_weight_kish`]):
    /// set from the spec, and not part of the state, whose moments keep the
    /// sum of squares it reads.
    #[serde(skip)]
    min_weight_kish: bool,
    /// Lazy cached Cholesky factor of `C + prior·scale·I` for `&self` reads
    /// (`predict`, `mahal`, `loglik`). Cleared on `&mut self` updates and
    /// window trims.
    #[serde(skip)]
    mahal_factor: crate::OnceCache<Option<crate::solve::SpdFactor>>,
}

/// [`EwCovModel`]'s working space for shrinkage: the shrunk copy of the
/// moments the statistics read, and `C u` for the fourth moments' step.
#[derive(Default)]
struct ShrunkWork {
    cov: Option<EwCov>,
    cu: Vec<f64>,
    d: Vec<f64>,
}

impl Serialize for EwCovModel {
    /// The derived layout, except at the tail: `win` and `shrink` each skip
    /// when absent, and `win` is written as nil when `shrink` follows it
    /// ([`EwCovCfg`]'s `Serialize` says why it is kept). Without shrinkage
    /// the bytes are the ones the derive wrote before it.
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(rename = "EwCovModel")]
        struct Out<'a> {
            cfg: &'a EwCovCfg,
            cov: &'a EwCov,
            mahal_q: &'a Option<crate::EwQuantile>,
            pca: &'a Option<Pca>,
            rows_since_pca: usize,
            since_pca: &'a Since,
            lag: &'a Option<crate::EwLagCov>,
            #[serde(skip_serializing_if = "Option::is_none")]
            win: Option<&'a Option<Windowed>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            shrink: Option<&'a crate::ShrinkState>,
        }
        let EwCovModel {
            cfg,
            cov,
            mahal_q,
            pca,
            rows_since_pca,
            since_pca,
            lag,
            win,
            shrink,
            std: _,
            view: _,
            stats_mask: _,
            shrunk: _,
            settle_held: _,
            min_weight_kish: _,
            decay_cache: _,
            mahal_factor: _,
        } = self;
        Out {
            cfg,
            cov,
            mahal_q,
            pca,
            rows_since_pca: *rows_since_pca,
            since_pca,
            lag,
            win: (win.is_some() || shrink.is_some()).then_some(win),
            shrink: shrink.as_ref(),
        }
        .serialize(ser)
    }
}

const STATS_INIT: u8 = 1;
const STATS_PARTIAL: u8 = 2;
const STATS_LOGLIK: u8 = 4;
const STATS_MAHAL: u8 = 8;

#[derive(Debug, Clone, Copy, Default)]
struct StatsMask(u8);

impl StatsMask {
    fn of(stats: &[EwCovStat]) -> Self {
        let mut mask = STATS_INIT;
        if stats.contains(&EwCovStat::PartialCorr) {
            mask |= STATS_PARTIAL;
        }
        if stats.contains(&EwCovStat::Loglik) {
            mask |= STATS_LOGLIK;
        }
        if stats.contains(&EwCovStat::Mahal) {
            mask |= STATS_MAHAL;
        }
        Self(mask)
    }

    #[inline]
    fn needs_precision(self) -> bool {
        (self.0 & (STATS_INIT | STATS_PARTIAL | STATS_LOGLIK)) != STATS_INIT
    }

    /// True when stats contain no precision, loglik, or mahal reads (only
    /// elementwise moments/correlations/shrinkage), so diagonal shrinkage can
    /// scale off-diagonals inline without copying `EwCov`.
    #[inline]
    fn diag_inline_ok(self) -> bool {
        self.0 == STATS_INIT
    }
}

impl PartialEq for StatsMask {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

type PreparedPrecision = (Option<Vec<f64>>, Option<f64>, Option<(f64, f64)>);

thread_local! {
    /// The working space of a Mahalanobis distance on this thread
    /// ([`MahalWork`]), lent to each read and left here for the next,
    /// whichever model reads it: a thread reads one at a time, so a bank of
    /// many groups keeps one factor a thread, not one a model. Lent, not
    /// borrowed, since a factorization past 64 features runs a parallel
    /// section ([`crate::scratch`]): a read that finds it lent out makes its
    /// own.
    static MAHAL_WORK: std::cell::Cell<Option<Box<MahalWork>>> =
        const { std::cell::Cell::new(None) };
}

/// What a Mahalanobis distance is read in ([`EwCovModel::mahal_in`]): the
/// factorization's working space (faer's scratch and the last factor,
/// written over), the order that factor is of, the solve's column and the
/// row's deviations. Each is written before it is read.
#[derive(Default)]
struct MahalWork {
    factor: crate::solve::FactorWork,
    order: usize,
    quad: crate::solve::QuadWork,
    delta: Vec<f64>,
}

/// What a window needs beyond the accumulator: where the clock has got to,
/// and the snapshots to subtract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Windowed {
    /// Clock of the last learned row, summed from the steps, which is the
    /// reference the statistics are read at (the state is pre-decay for the
    /// row being reported on): what decays a snapshot forward. The edge is
    /// the snapshots' stamps' ([`crate::Stamp`], task 175).
    clock: f64,
    snaps: crate::Snapshots<crate::Moments>,
    /// The accumulator's first learned row after each snapshot, whose
    /// weight is the precision prior over a window cut there
    /// ([`crate::window::FirstRows`]). `None` in a state saved before it,
    /// which reads a window's prior as one unit row at its start, as it was
    /// saved under (rule 5's forty-third exception).
    #[serde(default)]
    firsts: Option<crate::window::FirstRows>,
    /// Where the components stand against the window a read cuts (PLAN
    /// 688; [`crate::FitAge`]): `None` where they are served as they are.
    /// Absent then, so a state that never refreshed under a cut writes the
    /// bytes it did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fit_age: Option<crate::FitAge>,
}

impl Windowed {
    /// The precision prior in sum form of the window cut at `old`
    /// ([`crate::window::FirstRows::prior`]).
    fn prior(&self, old: &crate::Moments) -> Option<f64> {
        self.firsts
            .as_ref()?
            .prior(old.rows?, self.snaps.product(0)?)
    }
}

/// The next `n` slots of the row's output, for the caller to write whole:
/// `rest` keeps the slots after them. The output is sized once and every
/// slot written by index, so no slot is filled twice: a zero-fill of each
/// statistic's slots before the writes, where the writes are in a function
/// the compiler does not see through (`LowerTriangle::upper_rows_map`), was
/// a `memset` on every row: 5-12% of `ew_cov`'s sampled cycles on arm64,
/// and 6% of its time at 20 features (task 295).
fn slots<'a>(rest: &mut &'a mut [f64], n: usize) -> &'a mut [f64] {
    let (head, tail) = std::mem::take(rest).split_at_mut(n);
    *rest = tail;
    head
}

impl EwCovModel {
    /// The bytes of the snapshot the window's ring would take of the model
    /// as it stands, undecayed, with the low parts a window without decay
    /// keeps from its first row: what its shadow sizes the next one by.
    fn next_bytes(&self) -> usize {
        use crate::Offer;
        let now = crate::window::MomentsOf {
            cov: &self.cov,
            lam: 1.0,
        }
        .bytes();
        let lacks = !self.cfg.decay.decays() && self.cov.q_lo().is_none();
        now + if lacks { std::mem::size_of::<f64>() } else { 0 }
    }

    pub fn new(cfg: EwCovCfg) -> Result<Self, String> {
        cfg.validate()?;
        let cfg_window = cfg.window;
        let cadence = crate::Cadence::of(cfg.window_every, cfg.max_rows_between_snapshots);
        let cov = match cfg.precision_prior {
            Some(p) => EwCov::with_precision_prior(cfg.n_features, p)?,
            None => EwCov::new(cfg.n_features),
        };
        // Runs are a window's (docs/PLAN.md task 128).
        let cov = if cfg.window.is_some() {
            cov
        } else {
            cov.without_runs()
        };
        let mahal_q = if cfg.mahal_quantiles.is_empty() {
            None
        } else {
            Some(crate::EwQuantile::new(&cfg.mahal_quantiles)?)
        };
        let lag = if cfg.lags.is_empty() {
            None
        } else {
            Some(crate::EwLagCov::new(cfg.n_features, cfg.lags.clone())?)
        };
        let stats_mask = StatsMask::of(&cfg.stats);
        let shrink_state = cfg
            .shrinkage
            .as_ref()
            .map(|sh| crate::ShrinkState::new(sh, cfg.n_features));
        Ok(Self {
            cfg,
            cov,
            mahal_q,
            pca: None,
            rows_since_pca: 0,
            since_pca: Since::default(),
            lag,
            win: match cfg_window {
                Some(w) => Some(Windowed {
                    clock: 0.0,
                    snaps: crate::Snapshots::with_cadence(w, cadence)?,
                    firsts: Some(crate::window::FirstRows::default()),
                    fit_age: None,
                }),
                None => None,
            },
            shrink: shrink_state,
            std: Scratch::default(),
            view: crate::window::Kept::default(),
            stats_mask,
            shrunk: crate::window::Kept::default(),
            settle_held: false,
            min_weight_kish: false,
            decay_cache: crate::shrink::ExpCache::default(),
            mahal_factor: crate::OnceCache::new(),
        })
    }

    /// The accumulator the statistics are read from: the live one, or -- with
    /// a `window` -- the same accumulator with everything older than the
    /// window subtracted off.
    ///
    /// The subtraction is exact rather than approximate, because an EW sum
    /// contains its own past: everything before the row at the boundary's
    /// clock `u` is `lam^(t-u)` times the accumulator as it stood then, so
    /// `A(t) - lam^(t-u)·A(u)` is precisely the rest. The boundary is the
    /// oldest snapshot still inside the window, so the rows dropped are a
    /// superset of the rows the window excludes -- the guarantee is honoured
    /// exactly and the shortfall is at most one snapshot's spacing.
    ///
    /// The precision prior is the window's own: its first learned row at
    /// that row's weight, decayed as the rows are
    /// ([`crate::window::FirstRows`]), what a fresh accumulator fed the
    /// window's rows starts from. The subtraction is a difference of
    /// positives, so its precision falls with the fraction discarded
    /// (negligible at `window = 3·half_life`, where the correction is an
    /// eighth).
    fn view(&self) -> std::borrow::Cow<'_, EwCov> {
        use std::borrow::Cow;
        let Some(win) = self.win.as_ref() else {
            return Cow::Borrowed(&self.cov);
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0) else {
            return Cow::Borrowed(&self.cov);
        };
        if old.w == 0.0 {
            // The boundary carries no weight: nothing has aged out yet. Read
            // the accumulator itself rather than recomputing it from a
            // subtraction of zero, so a window nothing has reached reports
            // the untruncated numbers to the bit.
            return Cow::Borrowed(&self.cov);
        }
        match crate::truncated(&self.cov, old, f) {
            Some(mut cov) => {
                if let Some(sum) = win.prior(old) {
                    cov.set_window_prior(sum);
                }
                Cow::Owned(cov)
            }
            None => {
                // Nothing inside the window: every row since the boundary
                // carried no weight, as rows of weight 0 after a gap longer
                // than the window do. A gap alone does not empty it: the row
                // after a gap reads the window before its own decay (hard
                // rule 8), as the previous row left it, and is inside it
                // from then on. Report an empty state rather than dividing
                // by it.
                let k = self.cfg.n_features;
                let mut out = self.cov.clone();
                out.set_moments(&vec![0.0; k], &vec![0.0; k * k], 0.0, old.q.map(|_| 0.0));
                Cow::Owned(out)
            }
        }
    }

    /// [`Self::view`], written over the view `kept` holds rather than made
    /// afresh: the same numbers, field for field, borrowed from `kept` where
    /// `view` owns them.
    fn view_kept<'a>(
        &'a self,
        kept: &'a mut crate::window::Kept<crate::window::KeptView>,
    ) -> &'a EwCov {
        let Some(win) = self.win.as_ref() else {
            return &self.cov;
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0) else {
            return &self.cov;
        };
        if old.w == 0.0 {
            return &self.cov;
        }
        kept.get()
            .of(&self.cov, old, f, old.q.map(|_| 0.0), win.prior(old))
    }

    /// The components currently in force, if a refresh has happened.
    pub fn pca(&self) -> Option<&Pca> {
        self.pca.as_ref()
    }

    /// The Mahalanobis distance of `x` from the current moments, or NaN when
    /// no prior is configured or the solve fails. One Cholesky factorization
    /// and one triangular solve, O(k³).
    ///
    /// Under a `window`, from the window's moments, as every other statistic
    /// is: this read the live accumulator, so `mahal` was the distance from
    /// the whole history's mean in the whole history's metric, emitted beside
    /// a windowed mean and variance (review 2026-09-12, C14).
    pub fn mahal(&self, x: &[f64]) -> f64 {
        let view = self.view();
        let mut work = None;
        let (view, _) = self.shrunk(&view, &mut work);
        self.mahal_cached(view, x, self.second_moment_scale(view))
    }

    /// The shrinkage intensity of the moments `cov` a row reads (the live
    /// accumulator, or the window's): Kish's size the kept one, moved only
    /// by a learned row, for the live accumulator, and the window's own
    /// under a window, whose cut moves every row. 0 without shrinkage; NaN
    /// where Ledoit and Wolf's or OAS's cannot be said (`Q` unknown, or no
    /// weight).
    fn intensity_of(&self, cov: &EwCov) -> f64 {
        let (Some(sh), Some(st)) = (self.cfg.shrinkage.as_ref(), self.shrink.as_ref()) else {
            return 0.0;
        };
        let n = if self.win.is_some() {
            cov.n_kish()
        } else {
            st.kish()
        };
        crate::shrink::intensity(
            sh,
            cov.comoments().packed(),
            cov.k(),
            n,
            st.fourth().map(crate::Fourth::scaled),
            st.diag_fourth().map(|d| (d.m(), d.scales())),
        )
    }

    /// [`Self::intensity_of`] reusing `scratch` and optionally writing `√c_ii`
    /// into `sd_out` (returned as `(intensity, sd_ready)`).
    fn intensity_of_in(
        &self,
        cov: &EwCov,
        scratch: &mut Vec<f64>,
        sd_out: Option<&mut Vec<f64>>,
    ) -> (f64, bool) {
        let (Some(sh), Some(st)) = (self.cfg.shrinkage.as_ref(), self.shrink.as_ref()) else {
            return (0.0, false);
        };
        let n = if self.win.is_some() {
            cov.n_kish()
        } else {
            st.kish()
        };
        crate::shrink::intensity_in(
            sh,
            cov.comoments().packed(),
            cov.k(),
            n,
            st.fourth().map(crate::Fourth::scaled),
            st.diag_fourth().map(|d| (d.m(), d.scales())),
            scratch,
            sd_out,
        )
    }

    /// `cov` with its co-moments shrunk ([`EwCovCfg::shrinkage`]), written
    /// into `work`, and the intensity; `cov` itself and 0 without
    /// shrinkage, so a model without it reads what it always read.
    fn shrunk<'a>(&self, cov: &'a EwCov, work: &'a mut Option<EwCov>) -> (&'a EwCov, f64) {
        let Some(sh) = self.cfg.shrinkage.as_ref() else {
            return (cov, 0.0);
        };
        let s = self.intensity_of(cov);
        cov.shrunk_into(work, s, sh.target_kind());
        (work.as_ref().unwrap_or(cov), s)
    }

    /// [`Self::shrunk`] with reusable scratch in [`ShrunkWork`].
    fn shrunk_with<'a>(&self, cov: &'a EwCov, work: &'a mut ShrunkWork) -> (&'a EwCov, f64) {
        let Some(sh) = self.cfg.shrinkage.as_ref() else {
            return (cov, 0.0);
        };
        let (s, _) = self.intensity_of_in(cov, &mut work.cu, None);
        cov.shrunk_into(&mut work.cov, s, sh.target_kind());
        (work.cov.as_ref().unwrap_or(cov), s)
    }

    /// Out-of-sample Gaussian log-density of `x` under the moments kept (or
    /// the window's moments under a `window`), in the metric of
    /// `scale·(C + s·prior·I)`: `-0.5 * (k ln(2π) + ln|S| + (x − μ)ᵀ S⁻¹ (x − μ))`.
    /// NaN when `precision_prior` is not set, `scale` is not finite/positive,
    /// or the matrix fails to factorize.
    pub fn loglik(&self, x: &[f64]) -> f64 {
        let view = self.view();
        // The shrunk matrix's, as the emitted `loglik` and `mahal` read it.
        let mut work = None;
        let (view, _) = self.shrunk(&view, &mut work);
        self.mahal_and_loglik_cached(view, x, self.second_moment_scale(view))
            .1
    }

    /// What the second moments read from `cov` are multiplied by
    /// ([`EwCovCfg::bias`]): 1 under `bias`, and otherwise
    /// [`EwCov::unbiased_factor`], NaN while the read holds fewer than two
    /// rows of weight. One weighted row leaves the co-moments exactly zero
    /// and its spread undefined, and `W² − Q` alone cannot always say so:
    /// once a row of weight 0 has aged that one row, `W²` and `Q` are two
    /// roundings of the same number, and their difference can land a hair
    /// above zero, where the factor would turn a variance of 0/0 into 0.
    fn second_moment_scale(&self, cov: &EwCov) -> f64 {
        if self.cfg.bias {
            1.0
        } else if self.rows_read() < 2 {
            f64::NAN
        } else {
            cov.unbiased_factor()
        }
    }

    /// The rows of positive weight the statistics are read from: every one
    /// the accumulator has learned, or under a window those learned since
    /// its boundary. A row before the boundary carries none of the weight
    /// read, the boundary's own weight being what the window subtracts, or
    /// nothing when [`Self::view`] reads the live accumulator because that
    /// weight is 0.
    fn rows_read(&self) -> u64 {
        let live = self.cov.rows_learned();
        match self.win.as_ref().and_then(|win| win.snaps.boundary()) {
            Some((_, old)) => old.rows.map_or(live, |r| live.saturating_sub(r)),
            None => live,
        }
    }

    /// The Mahalanobis distance of `x` from `cov`'s moments in the metric of
    /// `scale·(C + s·prior·I)`: the co-moments and their ridge scaled
    /// together, so the squared distance is divided by `scale`.
    /// [`Self::mahal_of`] from the precision matrix `p` of `cov`
    /// ([`EwCov::precision`]): `d² = δᵀPδ / scale`. The same quantity by
    /// the same factorization, its inverse formed and read where `mahal_of`
    /// solves against the row; the two agree to rounding.
    fn mahal_by(cov: &EwCov, x: &[f64], p: &[f64], scale: f64) -> f64 {
        let d2 = Self::quad_by(cov, x, p, scale);
        if d2.is_finite() {
            d2.max(0.0).sqrt()
        } else {
            f64::NAN
        }
    }

    /// Squared Mahalanobis form `(x − μ)ᵀ (scale·(C + s·prior·I))⁻¹ (x − μ)`
    /// from the unscaled precision `p = (C + s·prior·I)⁻¹`.
    fn quad_by(cov: &EwCov, x: &[f64], p: &[f64], scale: f64) -> f64 {
        let k = cov.k();
        let delta: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| cov.deviation(i, xi))
            .collect();
        let quad: f64 = delta
            .iter()
            .enumerate()
            .map(|(i, di)| {
                di * p[i * k..(i + 1) * k]
                    .iter()
                    .zip(&delta)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
            })
            .sum();
        quad / scale
    }

    /// Gaussian log-density from squared Mahalanobis form `d2`, dimension `k`,
    /// `log_det_base = ln det(C + s·prior·I)`, and `scale`.
    fn loglik_from_quad(k: usize, scale: f64, log_det_base: f64, d2: f64) -> f64 {
        if !(scale.is_finite() && scale > 0.0 && log_det_base.is_finite() && d2.is_finite()) {
            return f64::NAN;
        }
        let kf = k as f64;
        let q = d2.max(0.0);
        let log_det = log_det_base + kf * scale.ln();
        -0.5 * (kf * std::f64::consts::TAU.ln() + log_det + q)
    }

    /// Cached Cholesky factor of `C + prior·scale·I` for immutable `&self`
    /// reads (`predict`, `mahal`, `loglik`), populated at most once per state.
    fn cached_mahal_factor(&self, cov: &EwCov) -> Option<&crate::solve::SpdFactor> {
        if !cov.has_precision_prior() {
            return None;
        }
        self.mahal_factor
            .get_or_init(|| {
                #[cfg(test)]
                MAHAL_CACHE_FACTORS.with(|n| n.set(n.get() + 1));
                let k = cov.k();
                let ridge = cov.precision_prior * cov.precision_scale;
                let mut work = MAHAL_WORK.take().unwrap_or_default();
                let f = work
                    .factor
                    .factor_ridged(cov.comoments().packed(), ridge, k);
                MAHAL_WORK.set(Some(work));
                f
            })
            .as_ref()
    }

    fn mahal_from_factor(
        f: &crate::solve::SpdFactor,
        cov: &EwCov,
        x: &[f64],
        scale: f64,
    ) -> (f64, f64) {
        let mut work = MAHAL_WORK.take().unwrap_or_default();
        let MahalWork { delta, quad, .. } = &mut *work;
        delta.clear();
        delta.extend(x.iter().enumerate().map(|(i, &xi)| cov.deviation(i, xi)));
        let d2 = f.solve_dot(delta, quad) / scale;
        MAHAL_WORK.set(Some(work));
        let mahal = if d2.is_finite() {
            d2.max(0.0).sqrt()
        } else {
            f64::NAN
        };
        (d2, mahal)
    }

    fn mahal_cached(&self, cov: &EwCov, x: &[f64], scale: f64) -> f64 {
        let Some(f) = self.cached_mahal_factor(cov) else {
            return f64::NAN;
        };
        Self::mahal_from_factor(f, cov, x, scale).1
    }

    fn mahal_and_loglik_cached(&self, cov: &EwCov, x: &[f64], scale: f64) -> (f64, f64) {
        let Some(f) = self.cached_mahal_factor(cov) else {
            return (f64::NAN, f64::NAN);
        };
        let (d2, mahal) = Self::mahal_from_factor(f, cov, x, scale);
        let ll = Self::loglik_from_quad(cov.k(), scale, f.log_det(), d2);
        (mahal, ll)
    }

    /// Both Mahalanobis distance and Gaussian log-density of `x` from one
    /// Cholesky factorization in this thread's [`MAHAL_WORK`].
    #[cold]
    #[inline(never)]
    fn mahal_and_loglik_of(cov: &EwCov, x: &[f64], scale: f64) -> (f64, f64) {
        let mut work = MAHAL_WORK.take().unwrap_or_default();
        let pair = Self::mahal_and_loglik_in(cov, x, scale, &mut work);
        MAHAL_WORK.set(Some(work));
        pair
    }

    #[cold]
    #[inline(never)]
    fn mahal_and_loglik_in(cov: &EwCov, x: &[f64], scale: f64, work: &mut MahalWork) -> (f64, f64) {
        if !cov.has_precision_prior() {
            return (f64::NAN, f64::NAN);
        }
        #[cfg(test)]
        LOGLIK_FACTORS.with(|n| n.set(n.get() + 1));
        let k = cov.k();
        let MahalWork {
            factor,
            order,
            quad,
            delta,
        } = work;
        if *order != k {
            #[cfg(test)]
            SPARE_DROPS.with(|n| n.set(n.get() + 1));
            factor.drop_spares();
            *order = k;
        }
        delta.clear();
        delta.extend(x.iter().enumerate().map(|(i, &xi)| cov.deviation(i, xi)));
        let ridge = cov.precision_prior * cov.precision_scale;
        match factor.factor_ridged(cov.comoments().packed(), ridge, k) {
            Some(f) => {
                let d2 = f.solve_dot(delta, quad) / scale;
                let log_det_base = f.log_det();
                factor.give(f);
                let mahal = if d2.is_finite() {
                    d2.max(0.0).sqrt()
                } else {
                    f64::NAN
                };
                let ll = Self::loglik_from_quad(k, scale, log_det_base, d2);
                (mahal, ll)
            }
            None => (f64::NAN, f64::NAN),
        }
    }

    /// The Mahalanobis distance of `x` from `cov`'s moments ([`Self::mahal_in`]),
    /// in this thread's working space ([`MAHAL_WORK`]), lent for the call.
    fn mahal_of(cov: &EwCov, x: &[f64], scale: f64) -> f64 {
        let mut work = MAHAL_WORK.take().unwrap_or_default();
        let d = Self::mahal_in(cov, x, scale, &mut work);
        MAHAL_WORK.set(Some(work));
        d
    }

    /// [`Self::mahal_of`] in `work`: the factor of `C + s·prior·I` written
    /// over the one the last call made, faer's scratch, the solve's column
    /// and the deviations kept, so a row allocates nothing for it (task
    /// 479). The factor is the one the allocating solve of the packed rows
    /// made (`solve_spd_ridged`, which the tests keep as the reference), and
    /// the distance its solution gives, to the bit. A factor of another
    /// order than the last is made afresh and the kept one dropped, so a
    /// thread keeps one factor, of the order it last read.
    fn mahal_in(cov: &EwCov, x: &[f64], scale: f64, work: &mut MahalWork) -> f64 {
        if !cov.has_precision_prior() {
            return f64::NAN;
        }
        let k = cov.k();
        let MahalWork {
            factor,
            order,
            quad,
            delta,
        } = work;
        if *order != k {
            factor.drop_spares();
            *order = k;
        }
        delta.clear();
        delta.extend(x.iter().enumerate().map(|(i, &xi)| cov.deviation(i, xi)));
        // From the packed rows themselves, with no square laid out.
        let ridge = cov.precision_prior * cov.precision_scale;
        match factor.factor_ridged(cov.comoments().packed(), ridge, k) {
            Some(f) => {
                let d2 = f.solve_dot(delta, quad) / scale;
                factor.give(f);
                if d2.is_finite() {
                    d2.max(0.0).sqrt()
                } else {
                    f64::NAN
                }
            }
            None => f64::NAN,
        }
    }

    /// Recompute the components from the current co-moments. A failed
    /// decomposition keeps the previous ones.
    fn refresh_pca(&mut self) {
        self.refresh_components();
        self.rows_since_pca = 0;
        self.since_pca.restart();
    }

    /// [`Self::refresh_pca`]'s arithmetic, the cadence left where it is.
    fn refresh_components(&mut self) {
        // From the moments the scores are read against: under a `window`, the
        // window's. This read the live co-moments, so `pc<j>_var`, the share
        // and the loadings were the whole history's while `pc<j>_score` was
        // centred on the window's mean -- a loading from one history applied
        // about the centre of another (review 2026-09-12, C14).
        // The variances along the components are the scaled co-moments'
        // (`EwCovCfg::bias`), as of this refresh; a common factor moves no
        // loading.
        let fresh = {
            let view = self.view();
            let mut work = None;
            let (view, _) = self.shrunk(&view, &mut work);
            let scale = self.second_moment_scale(view);
            Pca::of(
                &view.comoments().to_full(),
                self.cfg.n_features,
                self.cfg.pca,
                self.pca.as_ref(),
            )
            .map(|p| p.scaled(scale))
        };
        if let Some(p) = fresh {
            self.pca = Some(p);
        }
    }

    /// The accumulator itself, for callers that want the whole matrix rather
    /// than the pairwise statistics (docs/ENHANCEMENTS.md E30). At `k = 400`
    /// the pairwise form is 79,800 struct fields; this is one `k*k` array.
    pub fn cov(&self) -> &EwCov {
        &self.cov
    }

    /// The lagged cross-moments, when the spec asked for lags (E56).
    pub fn lag(&self) -> Option<&crate::EwLagCov> {
        self.lag.as_ref()
    }

    pub fn cfg(&self) -> &EwCovCfg {
        &self.cfg
    }

    /// The accumulated weight the statistics are read from: under a `window`,
    /// the weight inside it -- the number `predict` emits and gates
    /// `min_weight` on. This returned the live weight while the emitted field
    /// was windowed, so the bank's readers of the accessor (`Bank::coef`, a
    /// closed row) disagreed with the struct (review 2026-09-12, S15).
    pub fn n_eff(&self) -> f64 {
        self.window_n_eff()
    }

    /// Kish's size `W² / Σw²` of the rows the statistics are read from,
    /// inside the window under one, as [`Self::window_n_eff`] reads their
    /// weight: 0 where they hold none, or where the sum of squares is
    /// unknown (a state saved before it was kept). Without decay the
    /// window's sum is read from the pair of the live sum and the snapshot
    /// (`crate::sqsum::window_q`; PLAN 778). Where it keeps no digit of
    /// the window's sum (`crate::truncated`) and the weight keeps its
    /// digits, the window's count of rows (`crate::sqsum::window_rows`), 0
    /// in a snapshot with no count.
    fn window_kish(&self) -> f64 {
        let live = self.cov.n_kish();
        let Some(win) = self.win.as_ref() else {
            return live.unwrap_or(0.0);
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0) else {
            return live.unwrap_or(0.0);
        };
        if old.w == 0.0 {
            return live.unwrap_or(0.0);
        }
        let w = self.window_n_eff();
        let (Some(q_now), Some(q_old)) = (self.cov.q_sum(), old.q) else {
            return 0.0;
        };
        let rows = old.rows.map(|r| self.cov.rows_learned().saturating_sub(r));
        let (q, keeps) = crate::sqsum::window_q(q_now, self.cov.q_lo(), q_old, old.ql, f, rows);
        if w > 0.0 && keeps {
            w * (w / q)
        } else if w > 0.0 {
            crate::sqsum::window_rows(self.cov.rows_learned(), old.rows).unwrap_or(0.0)
        } else {
            0.0
        }
    }

    /// Whether the statistics meet `min_weight`: by Kish's size where the
    /// default floor reads it, else by the weight `n_eff`.
    #[inline]
    fn floor_met(&self, n_eff: f64) -> bool {
        if self.min_weight_kish {
            crate::sqsum::kish_meets(self.window_kish(), self.cfg.min_weight)
        } else {
            n_eff >= self.cfg.min_weight
        }
    }

    /// [`Self::floor_met`], from the Kish size the row's step already holds
    /// (`reported`, [`crate::OnlineModel::step_into`]'s read of the state
    /// before the row) where that is the size the floor reads: with no
    /// window, whose read the row's settle could move after the step's. The
    /// same number without a second read of it.
    #[inline]
    fn floor_met_reported(&self, n_eff: f64, reported: Option<f64>) -> bool {
        match reported {
            Some(n) if self.min_weight_kish && self.win.is_none() => {
                crate::sqsum::kish_meets(n, self.cfg.min_weight)
            }
            _ => self.floor_met(n_eff),
        }
    }

    /// The window's weight alone, as [`Self::view`]'s accumulator has it --
    /// one subtraction, with `crate::truncated`'s rule for an empty window --
    /// without the O(k²) copy the view is (review 2026-09-12, P3).
    fn window_n_eff(&self) -> f64 {
        let live = self.cov.n_eff();
        let Some(win) = self.win.as_ref() else {
            return live;
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0) else {
            return live;
        };
        if old.w == 0.0 {
            return live;
        }
        let w = live - f * old.w;
        if w <= crate::window::EMPTY_FRACTION * live || !w.is_finite() {
            0.0
        } else {
            w
        }
    }

    /// The accumulator the statistics are read from: under a `window`, the
    /// truncated one (empty when nothing is inside it), otherwise the live one.
    /// What `Bank::gram` and a closed row report (review 2026-09-12, S19).
    pub fn windowed_cov(&self) -> std::borrow::Cow<'_, EwCov> {
        self.view()
    }

    /// Output slot labels, in emission order (used for field names): the
    /// statistics, then `mahal_q<p>` per quantile level, then per component
    /// `j`: `pc<j>_var`, `pc<j>_share`, `pc<j>_loading_<column>` for each
    /// column and `pc<j>_score`.
    pub fn labels(
        names: &[String],
        stats: &[EwCovStat],
        mahal_quantiles: &[f64],
        pca: usize,
        lags: &[usize],
    ) -> Vec<String> {
        let mut out = Vec::new();
        for stat in stats {
            match stat {
                EwCovStat::Mean => out.extend(names.iter().map(|n| format!("mean_{n}"))),
                EwCovStat::Var => out.extend(names.iter().map(|n| format!("var_{n}"))),
                EwCovStat::Std => out.extend(names.iter().map(|n| format!("std_{n}"))),
                EwCovStat::Cov => {
                    for i in 0..names.len() {
                        for j in (i + 1)..names.len() {
                            out.push(format!("cov_{}_{}", names[i], names[j]));
                        }
                    }
                }
                EwCovStat::RawCov => {
                    for i in 0..names.len() {
                        for j in i..names.len() {
                            out.push(format!("raw_cov_{}_{}", names[i], names[j]));
                        }
                    }
                }
                EwCovStat::Corr => {
                    for i in 0..names.len() {
                        for j in (i + 1)..names.len() {
                            out.push(format!("corr_{}_{}", names[i], names[j]));
                        }
                    }
                }
                EwCovStat::PartialCorr => {
                    for i in 0..names.len() {
                        for j in (i + 1)..names.len() {
                            out.push(format!("partial_corr_{}_{}", names[i], names[j]));
                        }
                    }
                }
                EwCovStat::Mahal => out.push("mahal".to_string()),
                EwCovStat::Loglik => out.push("loglik".to_string()),
                EwCovStat::Shrinkage => out.push("shrinkage".to_string()),
                EwCovStat::LagCorr => {
                    for l in lags {
                        for a in names {
                            for b in names {
                                out.push(format!("lag_corr_l{l}_{a}_{b}"));
                            }
                        }
                    }
                }
            }
        }
        for q in mahal_quantiles {
            out.push(format!("mahal_q{q}"));
        }
        for j in 0..pca {
            out.push(format!("pc{j}_var"));
            out.push(format!("pc{j}_share"));
            out.extend(names.iter().map(|n| format!("pc{j}_loading_{n}")));
            out.push(format!("pc{j}_score"));
        }
        out
    }

    #[cfg(test)]
    fn read(&self, cov: &EwCov, x: &[f64]) -> Vec<f64> {
        let mut out = Vec::new();
        self.read_into(cov, cov, x, &mut out, &mut Vec::new(), 0.0, false);
        out
    }

    /// Outlined precision/loglik preparation so models requesting neither
    /// `PartialCorr` nor `Loglik` skip both `cfg.stats.contains(...)` scans
    /// and the factorization prologue in `read_into`.
    #[cold]
    #[inline(never)]
    fn prepare_precision_and_loglik(
        &self,
        cov: &EwCov,
        x: &[f64],
        scale: f64,
        use_cache: bool,
    ) -> PreparedPrecision {
        let (want_partial, want_loglik) = if (self.stats_mask.0 & STATS_INIT) != 0 {
            (
                (self.stats_mask.0 & STATS_PARTIAL) != 0,
                (self.stats_mask.0 & STATS_LOGLIK) != 0,
            )
        } else {
            (
                self.cfg.stats.contains(&EwCovStat::PartialCorr),
                self.cfg.stats.contains(&EwCovStat::Loglik),
            )
        };
        let (precision, log_det_base) = if want_partial {
            match cov.precision_with_log_det() {
                Some((p, ld)) => (Some(p), Some(ld)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let mahal_loglik = if !want_partial && want_loglik {
            Some(if use_cache {
                self.mahal_and_loglik_cached(cov, x, scale)
            } else {
                Self::mahal_and_loglik_of(cov, x, scale)
            })
        } else {
            None
        };
        (precision, log_det_base, mahal_loglik)
    }

    /// The row's statistics, into `out`, whatever it held; `std` is scratch
    /// for the standard deviations the correlations divide by, and `s` the
    /// shrinkage intensity `cov` was shrunk by, for its slot. `raw` is the
    /// same moments unshrunk: `raw_cov` is a summary of the data, `E_w[x_i
    /// x_j]`, which a regression is fitted from, and `lag_corr` has no
    /// shrunk lagged matrix beside it, so both read it, where every
    /// estimate of the covariance (`var`, `std`, `cov`, `corr`,
    /// `partial_corr`, `mahal`, `loglik`, the components) reads the shrunk.
    #[allow(clippy::too_many_arguments)]
    fn read_into(
        &self,
        cov: &EwCov,
        raw: &EwCov,
        x: &[f64],
        out: &mut Vec<f64>,
        std: &mut Vec<f64>,
        s: f64,
        use_cache: bool,
    ) {
        if self.stats_mask.needs_precision() {
            self.read_with_precision_into(cov, raw, x, out, std, s, use_cache);
            return;
        }
        let k = self.cfg.n_features;
        // Sized to the row's slots, which a stream keeps from row to row, so
        // from the second row on this moves nothing; every slot is then
        // written below, whatever `out` held.
        let n = self.cfg.n_outputs();
        if out.len() != n {
            out.resize(n, 0.0);
        }
        let mut rest = out.as_mut_slice();
        let scale = self.second_moment_scale(cov);
        let mut sd_ready = false;
        for stat in &self.cfg.stats {
            match stat {
                EwCovStat::Mean => {
                    for (i, o) in slots(&mut rest, k).iter_mut().enumerate() {
                        *o = cov.mean(i);
                    }
                }
                EwCovStat::Var => {
                    for (o, v) in slots(&mut rest, k).iter_mut().zip(cov.vars()) {
                        *o = scale * v;
                    }
                }
                EwCovStat::Std => {
                    if scale == 1.0 {
                        if std.len() != k {
                            std.resize(k, 0.0);
                        }
                        let dst = slots(&mut rest, k);
                        for ((o, s_dst), v) in dst.iter_mut().zip(std.iter_mut()).zip(cov.vars()) {
                            let sd = (scale * v).sqrt();
                            *o = sd;
                            *s_dst = sd;
                        }
                        sd_ready = true;
                    } else {
                        for (o, v) in slots(&mut rest, k).iter_mut().zip(cov.vars()) {
                            *o = (scale * v).sqrt();
                        }
                    }
                }
                EwCovStat::Cov => {
                    let dst = slots(&mut rest, k * (k - 1) / 2);
                    cov.comoments()
                        .upper_rows_map(k, dst, cov.means(), |v, _, _| scale * v);
                }
                EwCovStat::Corr => {
                    if !sd_ready {
                        if std.len() != k {
                            std.resize(k, 0.0);
                        }
                        for (o, v) in std.iter_mut().zip(cov.vars()) {
                            *o = v.sqrt();
                        }
                        sd_ready = true;
                    }
                    let dst = slots(&mut rest, k * (k - 1) / 2);
                    if k >= 9 {
                        cov.comoments().upper_rows_corr(k, dst, std, None);
                    } else {
                        cov.comoments().upper_rows_map(k, dst, std, correlation);
                    }
                }
                EwCovStat::RawCov => {
                    let dst = slots(&mut rest, k * (k + 1) / 2);
                    let mut idx = 0;
                    for i in 0..k {
                        for j in i..k {
                            dst[idx] = raw.raw(i, j);
                            idx += 1;
                        }
                    }
                }
                EwCovStat::Mahal => {
                    slots(&mut rest, 1)[0] = if use_cache {
                        self.mahal_cached(cov, x, scale)
                    } else {
                        Self::mahal_of(cov, x, scale)
                    };
                }
                EwCovStat::LagCorr => {
                    if std.len() != k {
                        std.resize(k, 0.0);
                    }
                    for (o, v) in std.iter_mut().zip(raw.vars()) {
                        *o = v.sqrt();
                    }
                    let dst = slots(&mut rest, self.cfg.lags.len() * k * k);
                    match &self.lag {
                        Some(lag) => lag_corrs_into(lag.comoments(), std, k, dst),
                        None => dst.fill(f64::NAN),
                    }
                }
                EwCovStat::Shrinkage => slots(&mut rest, 1)[0] = s,
                EwCovStat::PartialCorr | EwCovStat::Loglik => {
                    unreachable!("checked by stats_mask")
                }
            }
        }
        if self.mahal_q.is_some() || self.cfg.pca > 0 {
            self.read_tail_into(cov, x, k, rest);
        }
    }

    /// [`Self::read_into`] for diagonal shrinkage (`Σ̂ = (1 − s) C + s diag(C)`,
    /// finite `s`) when no precision/mahal/pca stat is requested: scales
    /// off-diagonals by `keep = 1.0 - s` inline without copying `EwCov`, and
    /// reuses `std` (`√c_ii`) when `sd_ready` holds — bit-identical to
    /// `shrunk_into` followed by `read_into`.
    fn read_into_diag_shrunk(
        &self,
        cov: &EwCov,
        out: &mut Vec<f64>,
        std: &mut Vec<f64>,
        s: f64,
        mut sd_ready: bool,
    ) {
        #[cfg(test)]
        INLINE_SHRUNK_READS.with(|n| n.set(n.get() + 1));
        let k = self.cfg.n_features;
        let n = self.cfg.n_outputs();
        if out.len() != n {
            out.resize(n, 0.0);
        }
        let mut rest = out.as_mut_slice();
        let scale = self.second_moment_scale(cov);
        let keep = 1.0 - s;
        for stat in &self.cfg.stats {
            match stat {
                EwCovStat::Mean => {
                    for (i, o) in slots(&mut rest, k).iter_mut().enumerate() {
                        *o = cov.mean(i);
                    }
                }
                EwCovStat::Var => {
                    for (o, v) in slots(&mut rest, k).iter_mut().zip(cov.vars()) {
                        *o = scale * v;
                    }
                }
                EwCovStat::Std => {
                    if sd_ready && scale == 1.0 {
                        slots(&mut rest, k).copy_from_slice(&std[..k]);
                    } else {
                        for (o, v) in slots(&mut rest, k).iter_mut().zip(cov.vars()) {
                            *o = (scale * v).sqrt();
                        }
                    }
                }
                EwCovStat::Cov => {
                    let dst = slots(&mut rest, k * (k - 1) / 2);
                    if scale == 1.0 {
                        cov.comoments()
                            .upper_rows_map(k, dst, cov.means(), |v, _, _| keep * v);
                    } else {
                        cov.comoments()
                            .upper_rows_map(k, dst, cov.means(), |v, _, _| scale * (keep * v));
                    }
                }
                EwCovStat::Corr => {
                    if !sd_ready {
                        if std.len() != k {
                            std.resize(k, 0.0);
                        }
                        for (o, v) in std.iter_mut().zip(cov.vars()) {
                            *o = v.sqrt();
                        }
                        sd_ready = true;
                    }
                    let dst = slots(&mut rest, k * (k - 1) / 2);
                    if k >= 9 {
                        cov.comoments().upper_rows_corr(k, dst, std, Some(keep));
                    } else {
                        cov.comoments()
                            .upper_rows_map(k, dst, std, |v, si, sj| correlation(keep * v, si, sj));
                    }
                }
                EwCovStat::RawCov => {
                    let dst = slots(&mut rest, k * (k + 1) / 2);
                    let mut idx = 0;
                    for i in 0..k {
                        for j in i..k {
                            dst[idx] = cov.raw(i, j);
                            idx += 1;
                        }
                    }
                }
                EwCovStat::LagCorr => {
                    if !sd_ready {
                        if std.len() != k {
                            std.resize(k, 0.0);
                        }
                        for (o, v) in std.iter_mut().zip(cov.vars()) {
                            *o = v.sqrt();
                        }
                        sd_ready = true;
                    }
                    let dst = slots(&mut rest, self.cfg.lags.len() * k * k);
                    match &self.lag {
                        Some(lag) => lag_corrs_into(lag.comoments(), std, k, dst),
                        None => dst.fill(f64::NAN),
                    }
                }
                EwCovStat::Shrinkage => slots(&mut rest, 1)[0] = s,
                EwCovStat::Mahal | EwCovStat::PartialCorr | EwCovStat::Loglik => {
                    unreachable!("checked by diag_inline_ok")
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn read_with_precision_into(
        &self,
        cov: &EwCov,
        raw: &EwCov,
        x: &[f64],
        out: &mut Vec<f64>,
        std: &mut Vec<f64>,
        s: f64,
        use_cache: bool,
    ) {
        let k = self.cfg.n_features;
        let n = self.cfg.n_outputs();
        if out.len() != n {
            out.resize(n, 0.0);
        }
        let mut rest = out.as_mut_slice();
        let scale = self.second_moment_scale(cov);
        let (precision, log_det_base, mahal_loglik) =
            self.prepare_precision_and_loglik(cov, x, scale, use_cache);
        for stat in &self.cfg.stats {
            match stat {
                EwCovStat::Mean => {
                    for (i, o) in slots(&mut rest, k).iter_mut().enumerate() {
                        *o = cov.mean(i);
                    }
                }
                EwCovStat::Var => {
                    for (o, v) in slots(&mut rest, k).iter_mut().zip(cov.vars()) {
                        *o = scale * v;
                    }
                }
                EwCovStat::Std => {
                    for (o, v) in slots(&mut rest, k).iter_mut().zip(cov.vars()) {
                        *o = (scale * v).sqrt();
                    }
                }
                EwCovStat::Cov => {
                    let dst = slots(&mut rest, k * (k - 1) / 2);
                    cov.comoments()
                        .upper_rows_map(k, dst, cov.means(), |v, _, _| scale * v);
                }
                EwCovStat::RawCov => {
                    let dst = slots(&mut rest, k * (k + 1) / 2);
                    let mut idx = 0;
                    for i in 0..k {
                        for j in i..k {
                            dst[idx] = raw.raw(i, j);
                            idx += 1;
                        }
                    }
                }
                EwCovStat::Corr => {
                    if std.len() != k {
                        std.resize(k, 0.0);
                    }
                    for (o, v) in std.iter_mut().zip(cov.vars()) {
                        *o = v.sqrt();
                    }
                    let dst = slots(&mut rest, k * (k - 1) / 2);
                    cov.comoments().upper_rows_map(k, dst, std, correlation);
                }
                EwCovStat::PartialCorr => {
                    let dst = slots(&mut rest, k * (k - 1) / 2);
                    match &precision {
                        Some(p) => partial_corrs_into(p, k, dst, std),
                        None => dst.fill(f64::NAN),
                    }
                }
                EwCovStat::Mahal => {
                    slots(&mut rest, 1)[0] = match (&precision, mahal_loglik) {
                        (Some(p), _) => Self::mahal_by(cov, x, p, scale),
                        (None, Some((m, _))) => m,
                        (None, None) => Self::mahal_of(cov, x, scale),
                    }
                }
                EwCovStat::Loglik => {
                    slots(&mut rest, 1)[0] = match (&precision, log_det_base, mahal_loglik) {
                        (Some(p), Some(ld), _) => {
                            let d2 = Self::quad_by(cov, x, p, scale);
                            Self::loglik_from_quad(k, scale, ld, d2)
                        }
                        (_, _, Some((_, ll))) => ll,
                        _ => f64::NAN,
                    }
                }
                EwCovStat::Shrinkage => slots(&mut rest, 1)[0] = s,
                EwCovStat::LagCorr => {
                    if std.len() != k {
                        std.resize(k, 0.0);
                    }
                    for (o, v) in std.iter_mut().zip(raw.vars()) {
                        *o = v.sqrt();
                    }
                    let dst = slots(&mut rest, self.cfg.lags.len() * k * k);
                    match &self.lag {
                        Some(lag) => lag_corrs_into(lag.comoments(), std, k, dst),
                        None => dst.fill(f64::NAN),
                    }
                }
            }
        }
        if self.mahal_q.is_some() || self.cfg.pca > 0 {
            self.read_tail_into(cov, x, k, rest);
        }
    }

    #[cold]
    #[inline(never)]
    fn read_tail_into(&self, cov: &EwCov, x: &[f64], k: usize, mut rest: &mut [f64]) {
        if let Some(q) = &self.mahal_q {
            // `restore` holds the sketch's levels to the cfg's.
            let dst = slots(&mut rest, q.levels().len());
            for (l, o) in dst.iter_mut().enumerate() {
                *o = q.get(l).unwrap_or(f64::NAN);
            }
        }
        if self.cfg.pca > 0 {
            let dst = slots(&mut rest, self.cfg.pca * (k + 3));
            match &self.pca {
                Some(p) => {
                    // A component per `k + 3` slots. The model refreshes all
                    // `pca` of them at once; a loaded state may hold fewer,
                    // and their slots are NaN, where the row was short.
                    let mut comps = dst.chunks_exact_mut(k + 3);
                    for (j, o) in (0..p.r()).zip(comps.by_ref()) {
                        let v = &p.loadings[j * k..(j + 1) * k];
                        let (head, tail) = o.split_at_mut(2);
                        head[0] = p.eig[j];
                        head[1] = if p.trace > 0.0 {
                            p.eig[j] / p.trace
                        } else {
                            f64::NAN
                        };
                        let (load, score_at) = tail.split_at_mut(k);
                        load.copy_from_slice(v);
                        // The row's coordinate along the component, about the
                        // current mean: loadings frozen, centre live.
                        let score = v
                            .iter()
                            .zip(x)
                            .enumerate()
                            .fold(0.0, |acc, (i, (vi, xi))| acc + vi * cov.deviation(i, *xi));
                        score_at[0] = score;
                    }
                    comps.for_each(|o| o.fill(f64::NAN));
                }
                None => dst.fill(f64::NAN),
            }
        }
        debug_assert!(rest.is_empty(), "every slot is written");
    }

    /// The rows' fourth moments, for Ledoit and Wolf's intensity, stepped
    /// before [`EwCov::update`] by its own mixing factors, from the
    /// deviations and co-moments it is about to consume. Out of line, so a
    /// model without shrinkage steps as it did before: the update's one
    /// call site, inlined as it was.
    #[inline(never)]
    fn learn_fourth(&mut self, x: &[f64], lam: f64, weight: f64) {
        if let Some(st) = self.shrink.as_mut()
            && st.tracks_fourth()
            && let Some((a, b)) = self.cov.mixing(lam, weight)
        {
            let work = self.shrunk.get();
            let k = x.len();
            if work.d.len() != k {
                work.d.resize(k, 0.0);
            }
            for (((di, &xi), &mi), &li) in work
                .d
                .iter_mut()
                .zip(x)
                .zip(self.cov.means())
                .zip(self.cov.means_lo())
            {
                *di = crate::comp::dev(xi, mi, li);
            }
            st.learn(self.cov.comoments().packed(), &work.d, a, b, &mut work.cu);
        }
    }

    /// [`crate::OnlineModel::predict`], into the caller's buffer: what
    /// `step` reports, read before the row (task 270, M-4). `reported` is
    /// the Kish size the row's step holds of the state before it
    /// ([`crate::Step::target_kish`]), `None` for a read with no step.
    /// `kept` holds the window's view between rows ([`Self::view_kept`]).
    #[allow(clippy::too_many_arguments)]
    fn predict_into(
        &self,
        x: &[f64],
        d_clock: f64,
        reported: Option<f64>,
        out: &mut crate::Step,
        std: &mut Vec<f64>,
        kept: &mut crate::window::Kept<crate::window::KeptView>,
        shrunk: &mut crate::window::Kept<ShrunkWork>,
        use_cache: bool,
    ) {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            *out = refused;
            return;
        }
        // With a `window`, every statistic -- and `n_eff` with them -- comes
        // from the truncated accumulator, so `min_weight` gates on the
        // weight *inside* the window, which stops growing once the window is
        // full rather than rising for the life of the stream.
        // The weight gates, and the view is built only when there is a
        // statistic to read from it: an `ew_cov` that emits none (E43's
        // accumulate-only use) built the O(k²) copy every row for its
        // `n_eff` (review 2026-09-12, P3).
        let n_eff = self.window_n_eff();
        if self.cfg.n_outputs() == 0 {
            out.pred.clear();
        } else if self.floor_met_reported(n_eff, reported) {
            let view = self.view_kept(kept);
            // One call of the read, so it is inlined as it was before
            // shrinkage. For diagonal shrinkage with elementwise stats alone,
            // scale off-diagonals inline without copying `EwCov`.
            if let Some(sh) = self.cfg.shrinkage.as_ref() {
                if sh.is_diagonal()
                    && self.stats_mask.diag_inline_ok()
                    && self.mahal_q.is_none()
                    && self.cfg.pca == 0
                {
                    let work = shrunk.get();
                    let (s, sd_ready) = self.intensity_of_in(view, &mut work.cu, Some(std));
                    if !s.is_nan() {
                        self.read_into_diag_shrunk(view, &mut out.pred, std, s, sd_ready);
                    } else {
                        view.shrunk_into(&mut work.cov, s, sh.target_kind());
                        let cov = work.cov.as_ref().unwrap_or(view);
                        self.read_into(cov, view, x, &mut out.pred, std, s, use_cache);
                    }
                } else {
                    let (cov, s) = self.shrunk_with(view, shrunk.get());
                    self.read_into(cov, view, x, &mut out.pred, std, s, use_cache);
                }
            } else {
                self.read_into(view, view, x, &mut out.pred, std, 0.0, use_cache);
            }
        } else {
            out.pred.clear();
            out.pred.resize(self.cfg.n_outputs(), f64::NAN);
        }
        out.n_eff = n_eff;
        out.extra = None;
    }
}

impl crate::OnlineModel for EwCovModel {
    fn min_weight_kish(&self) -> bool {
        self.min_weight_kish
    }

    /// The moments keep their sum of squares whatever the floor, so the
    /// floor reads it from the first row, a loaded state's too.
    fn set_min_weight_kish(&mut self, on: bool) {
        self.min_weight_kish = on;
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        if !self.min_weight_kish {
            return false;
        }
        out.push(self.window_kish());
        true
    }

    /// The window keys the row's snapshot by its stamp (task 175), and the
    /// components' cadence measures its clock by it (task 180), only when
    /// there are components: without, the cadence never moves.
    fn stamp_next(&mut self, stamp: crate::Stamp) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.stamp_next(stamp);
        }
        if self.cfg.pca > 0 {
            self.since_pca.stamp_next(stamp);
        }
        // The row about to be read: the window is cut at its stamp (PLAN
        // 688), so what is read of the model from here is the row's read.
        self.settle_at(stamp);
    }

    fn settle(&mut self, stamp: crate::Stamp) {
        self.settle_at(stamp);
    }

    fn settle_step(&mut self, d_clock: f64) {
        self.settle_for_step(d_clock);
    }

    fn hold_settle(&mut self) {
        self.settle_held = true;
    }

    fn read_copy_at(&self, stamp: crate::Stamp) -> Option<Self> {
        self.copy_read_at(stamp)
    }

    fn solved_copy(&self) -> Option<Self> {
        self.copy_solved()
    }

    fn window_emptied(&self) -> bool {
        self.emptied()
    }

    fn read_key_at(&self, stamp: crate::Stamp) -> Option<crate::CutKey> {
        self.cut_key(stamp)
    }

    fn read_key_holds(&self, stamp: crate::Stamp, key: &crate::CutKey) -> bool {
        self.cut_key_holds(stamp, key)
    }

    fn predict_settled_into(
        &self,
        x: &[f64],
        _y: &[Option<f64>],
        d_clock: f64,
        out: &mut crate::Step,
    ) {
        self.read_settled_into(x, d_clock, out);
    }

    fn set_window_budget(&mut self, budget: Option<crate::WindowBudget>) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.set_budget(budget);
            self.mahal_factor.clear();
        }
    }

    /// The co-moments' per-row update; the lagged cross-moments stay on
    /// one thread.
    fn set_gram_threads(&mut self, threads: usize) {
        self.cov.set_threads(threads);
    }

    fn set_window_closed(&mut self, closed: crate::WindowClosed) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.set_closed(closed);
        }
    }

    fn window_over_budget(&self) -> Option<(usize, crate::Cadence)> {
        self.win.as_ref().and_then(|win| win.snaps.over_budget())
    }

    /// The ring's shadow, its snapshots formed as the step forms them
    /// (docs/PLAN.md task 115 (d)).
    fn window_shadow(&self) -> Option<crate::WindowShadow> {
        let win = self.win.as_ref()?;
        Some(crate::WindowShadow::new(
            win.clock,
            &win.snaps,
            self.next_bytes(),
        ))
    }

    fn window_bytes(&self) -> u64 {
        self.win.as_ref().map_or(0, |w| w.snaps.bytes() as u64)
    }

    fn window_could_refuse(&self, rows: usize) -> bool {
        self.win
            .as_ref()
            .is_some_and(|win| win.snaps.could_refuse(rows, self.next_bytes()))
    }

    /// The step, into the caller's buffer (task 270, M-4).
    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut crate::Step,
    ) {
        // A value that is not usable, by the rule every model keeps
        // (`OnlineModel`): a feature that is not a number reached the
        // co-moments and the lag matrices through the zero-weight update's
        // `0 · d`, and with a weight the ring (docs/PLAN.md task 183). A row
        // of weight 0 takes no ring slot (`EwLagCov`), so the rows either
        // side of a refused row are adjacent, as they are when the plumbing
        // skips one.
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        // The window cut at this row's stamp (PLAN 688), unless the stream
        // has brought it there.
        // `step_into` read the sizes before the cut: where it moved, the
        // report takes those of the rows left. The floor reads its own.
        if !std::mem::take(&mut self.settle_held) && self.settle_for_step(d_clock) {
            self.target_kish_into(&mut out.target_kish);
        }
        // Statistics are read before this row is folded in, so an `ew_cov`
        // column is usable as a feature for the same row without leaking it.
        let mut std = std::mem::take(&mut self.std.0);
        let mut kept = self.view.take();
        let mut shrunk = self.shrunk.take();
        let reported = out.target_kish.first().copied();
        self.predict_into(
            x,
            d_clock,
            reported,
            out,
            &mut std,
            &mut kept,
            &mut shrunk,
            false,
        );
        self.shrunk.put(shrunk);
        self.std.0 = std;
        self.view.put(kept);
        self.mahal_factor.clear();
        let decay = self.cfg.decay;
        let lam = self.decay_cache.get_or(d_clock, |d| decay.factor(d));
        if let Some(q) = self.mahal_q.as_mut() {
            // The row's own out-of-sample score joins the history it will be
            // thresholded against, as `resid_quantiles` does for |resid|.
            let slot = self
                .cfg
                .stats
                .iter()
                .take_while(|s| **s != EwCovStat::Mahal)
                .map(|s| self.cfg.width(s))
                .sum::<usize>();
            let score = out.pred[slot];
            // A zero-weight row is scored but not seen: its distance stays out
            // of the history the quantiles threshold against, as the stream
            // keeps a zero-weight residual out of `resid_quantiles` (review
            // 2026-09-12, S28). The clock reaches the history on every row,
            // scored or not.
            q.age(lam);
            if score.is_finite() && weight > 0.0 {
                q.add(score, weight);
            }
        }
        // Before the accumulator moves: the lagged update reads the same
        // pre-row weight and mean `EwCov::update` is about to consume, which
        // is what makes `l = 0` its co-moments to the bit.
        if let Some(lag) = self.lag.as_mut() {
            lag.update(
                x,
                (self.cov.means(), self.cov.means_lo()),
                self.cov.n_eff(),
                lam,
                weight,
            );
        }
        // The snapshot is the state *before* this row, decayed to this row's
        // clock, so subtracting it later retains this row and everything
        // after it. Taken before the update, and keyed by the row's stamp
        // (task 175) beside the clock the model accumulates itself, so the
        // cadence is counted in the stream and the boundary cannot depend on
        // how the data was chunked (hard rule 3).
        // A window without decay subtracts its snapshots' Kish sums as pairs
        // (PLAN 778): kept from the first row, or from the first after a
        // state saved before them is loaded.
        if self.win.is_some() && !self.cfg.decay.decays() {
            self.cov.keep_square_lo();
        }
        let late = self.win.as_ref().is_some_and(|w| w.snaps.next_is_late());
        if let Some(win) = self.win.as_mut().filter(|_| late) {
            // A row older than the newest snapshot, learned when its label
            // came (PLAN 670): taken into every snapshot younger than it,
            // with no step.
            let mut from = None;
            let own = win.snaps.absorb_late(&[lam], |snap, f| {
                if from.is_none() {
                    from = Some(snap.rows);
                }
                snap.absorb(x, weight / f[0]);
            });
            if let Some(first) = win.firsts.as_mut() {
                let at = win.snaps.product(0).unwrap_or(crate::window::Product::ONE);
                first.absorb_late(from.flatten(), own.then_some((weight, at)));
            }
        } else if let Some(win) = self.win.as_mut() {
            // Built inside the closure so the O(k²) snapshot is only formed on
            // the rows `offer` keeps, not on every row (review 2026-09-18, P1).
            win.snaps
                .learn_decayed(&mut win.clock, d_clock, &[lam], || {
                    crate::window::MomentsOf {
                        cov: &self.cov,
                        lam,
                    }
                });
            if let Some(first) = win.firsts.as_mut() {
                if win.snaps.took_last() {
                    first.snapshot(self.cov.rows_learned());
                }
                if let Some(edge) = win.snaps.boundary().and_then(|(_, old)| old.rows) {
                    first.trim(edge);
                }
            }
        }
        if self.shrink.is_some() {
            self.learn_fourth(x, lam, weight);
        }
        self.cov.update(x, lam, weight);
        if late {
            self.cov.forget_runs();
        }
        if weight > 0.0
            && let Some(win) = self.win.as_mut()
            && let (Some(first), Some(at)) = (win.firsts.as_mut(), win.snaps.product(0))
        {
            first.learned(self.cov.rows_learned(), weight, at);
        }
        // Kish's size as of this learned row: a row that only ages the
        // moments keeps it ([`crate::ShrinkState`]).
        if weight > 0.0
            && let Some(st) = self.shrink.as_mut()
        {
            st.kish = self.cov.n_kish();
        }
        if self.cfg.pca > 0 {
            // A checkpoint after the update, on the clock or the rows,
            // whichever comes first, as the regressions' solves (task 161).
            // Both count every row the model is stepped with, rows of weight
            // zero included -- the rule the window's snapshots keep (review
            // 2026-09-26, C7; review 2026-10-05, CB3) -- so the components a
            // row is scored on never depend on the chunking and `predict`
            // sees the same frozen ones `step` does. The clock is measured on
            // the row's stamp (task 180).
            self.rows_since_pca += 1;
            self.since_pca.step(d_clock);
            let by_clock = self.cfg.pca_every <= 0.0 || self.since_pca.reached(self.cfg.pca_every);
            let by_rows = self.rows_since_pca >= self.cfg.max_rows_between_pca as usize;
            // Components refreshed while the scale was not yet defined (one
            // row read, or Kish's size not past 1, under `bias = false`)
            // carry NaN variances, and are refreshed again on the next row,
            // where the scale may be: waiting for the cadence kept them for
            // all of it, on a first row whose weight alone reaches
            // `min_weight`, and under a window right after a gap that
            // emptied it (review 2026-11-23, COV-1).
            let undefined = self.pca.as_ref().is_none_or(|p| p.trace.is_nan());
            if self.floor_met(self.n_eff()) && (undefined || by_clock || by_rows) {
                self.refresh_or_mark();
            } else {
                self.learned_without_refresh();
            }
        }
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> crate::Step {
        let mut out = crate::Step::default();
        if let Some(copy) = self
            .next_stamp(d_clock)
            .and_then(|now| self.copy_read_at(now))
        {
            copy.read_settled_into(x, d_clock, &mut out);
            return out;
        }
        self.predict_into(
            x,
            d_clock,
            None,
            &mut out,
            &mut Vec::new(),
            &mut crate::window::Kept::default(),
            &mut crate::window::Kept::default(),
            true,
        );
        out
    }

    fn state(&self) -> crate::State {
        crate::State::new(crate::ModelState::EwCovModel(Box::new(self.clone())))
    }

    fn clear_lags(&mut self) {
        if let Some(lag) = self.lag.as_mut() {
            lag.clear();
        }
    }

    fn restore(s: &crate::State) -> Result<Self, crate::StateError> {
        Self::restore_owned(s.clone())
    }

    /// [`Self::restore`] taking the state, so its model is moved, not cloned.
    fn restore_owned(s: crate::State) -> Result<Self, crate::StateError> {
        crate::check_schema(&s)?;
        match s.model {
            crate::ModelState::EwCovModel(m) => {
                let mut m = *m;
                crate::model::check_cfg("ew_cov", m.cfg.validate())?;
                // Levels need the sketch they are read from.
                if m.mahal_q.is_none() && !m.cfg.mahal_quantiles.is_empty() {
                    return Err(crate::StateError::Invalid(
                        "ew_cov: it is damaged, since it saved nothing for its mahal_quantiles. Load an undamaged copy of the state file, or rebuild it from its input."
                            .into(),
                    ));
                }
                // A state written before task 48, resumed under a spec that
                // has since gained `lags`: the ring cannot be recovered, so
                // it starts empty and the matrices from zero.
                if m.lag.is_none() && !m.cfg.lags.is_empty() {
                    m.lag = Some(
                        crate::EwLagCov::new(m.cfg.n_features, m.cfg.lags.clone())
                            .map_err(crate::StateError::Invalid)?,
                    );
                }
                // What the cfg asks for, the state carries, at the cfg's
                // width, and nothing else; `restore` checked none of it
                // (review 2026-09-18, B3).
                let k = m.cfg.n_features;
                let lag_ok = match &m.lag {
                    Some(l) => l.has_shape(k, &m.cfg.lags),
                    None => m.cfg.lags.is_empty(),
                };
                let pca_ok = m.pca.as_ref().is_none_or(|p| {
                    p.eig.len() <= m.cfg.pca && p.loadings.len() == p.eig.len() * k
                });
                // What the shrinkage reads, where the cfg asks for it.
                let shrink_ok = match (&m.cfg.shrinkage, &m.shrink) {
                    (Some(sh), Some(st)) => st.fits(sh, k),
                    (None, None) => true,
                    _ => false,
                };
                // And inside the sketch and the window's snapshots, which
                // a row indexes (review 2026-10-06, CB2).
                let parts = m.mahal_q.as_ref().is_none_or(crate::EwQuantile::has_shape)
                    && m.win.as_ref().is_none_or(|w| {
                        w.snaps
                            .iter()
                            .all(|s| s.has_shape(k) && s.low_part_follows(m.cov.q_lo()))
                    });
                if !m.cov.has_shape(k)
                    || !parts
                    || m.mahal_q.as_ref().map_or(&[][..], |q| q.levels())
                        != m.cfg.mahal_quantiles.as_slice()
                    || !lag_ok
                    || !pca_ok
                    || m.win.is_some() != m.cfg.window.is_some()
                    || m.win
                        .as_ref()
                        .is_some_and(|w| w.fit_age.is_some() && m.cfg.pca == 0)
                    || !shrink_ok
                {
                    return Err(crate::StateError::Invalid(
                        "ew_cov: it is damaged, since its running sums have the wrong shape. Load an undamaged copy of the state file, or rebuild it from its input."
                            .into(),
                    ));
                }
                // The runs follow the window, not the file: a state written
                // before the flag tracks them, which a model without a
                // window never reads (task 128); and a windowed model whose
                // runs are off would read every held slot as moving, so it
                // is refused (review 2026-09-26, C4).
                match m.cfg.window {
                    None => m.cov.set_runs_off(),
                    Some(_) if !m.cov.keeps_runs() => {
                        return Err(crate::StateError::Invalid(
                            "ew_cov: it is damaged, since it has a hard window, but it saved nothing its window reads. Load an undamaged copy of the state file, or rebuild it from its input."
                                .into(),
                        ));
                    }
                    Some(_) => {}
                }
                m.stats_mask = StatsMask::of(&m.cfg.stats);
                Ok(m)
            }
            other => Err(crate::StateError::WrongModel {
                expected: "ew_cov",
                found: other.kind(),
            }),
        }
    }

    /// `ew_cov` has no targets; one nominal target carries all the slots.
    /// Zero: `ew_cov` regresses nothing, it reports statistics. The slot count
    /// callers want is [`EwCovCfg::n_outputs`], which is not `n_targets`-derived
    /// here as it is for every other model.
    fn n_targets(&self) -> usize {
        0
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_outputs(&self) -> usize {
        self.cfg.n_outputs()
    }
}

#[cfg(test)]
mod bias_tests;

#[cfg(test)]
pub(crate) mod rounding;

#[cfg(test)]
mod damaged_state_tests;

#[cfg(test)]
mod tests;

/// The blocked Gram update (E51, docs/PLAN.md task 71).
///
/// Every test here runs the *same* rows through both paths and compares. The
/// point is not that the blocked path is self-consistent -- it is that the
/// existing recursion is the oracle, since that is the one every shipped
/// number has always come from.
#[cfg(test)]
mod block_tests;

#[cfg(test)]
mod refusal_tests;

#[cfg(test)]
mod path_tests;

#[cfg(test)]
mod symmetry_tests;

#[cfg(test)]
mod emit_tests;

#[cfg(test)]
mod shrink_tests;

#[cfg(test)]
mod survivor_tests;

#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod read_tests;

#[cfg(test)]
#[path = "ewcov/bytes_tests.rs"]
mod bytes_tests;

#[cfg(test)]
#[path = "ewcov/q_parts_tests.rs"]
mod q_parts_tests;
