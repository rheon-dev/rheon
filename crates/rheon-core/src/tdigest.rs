//! `TDigest`: Dunning and Ertl's merging t-digest at a compression `delta`
//! (T. Dunning and O. Ertl, "Computing extremely accurate quantiles using
//! t-digests", 2019), for a quantile whose error is uniform in rank, where a
//! sketch of relative accuracy misreads (values near 0, of both signs).
//!
//! The scale function is `k_1`:
//!
//! ```text
//! k(q) = delta / (2 pi) * asin(2q - 1),    q in [0, 1]
//! ```
//!
//! which spans `delta / 2` over `q`. A centroid (mean `c`, weight `w`)
//! covers the mass from `W` (the weight before it) to `W + w`, and may span
//! at most 1 in `k`. State: the centroids ascending by mean, the minimum and
//! maximum seen, the total weight, and a buffer of rows not yet merged.
//!
//! **Merge pass**, run when the buffer holds `8 delta` rows, and on a copy at
//! a read: the old centroids and the buffered rows (each a centroid of its
//! own weight) sorted by mean (stable, centroids first on a tie); `N` their
//! total weight. Walk them in order with the running centroid `(c, w)` and
//! the weight `W` before it, and the limit `q_lim = k^-1(k(W/N) + 1)`, taken
//! as 1 where `k(W/N) + 1` is past `delta / 4`. The next `(c', w')`:
//!
//! ```text
//! (W + w + w') / N <= q_lim:  w <- w + w',  c <- c + (c' - c) w' / w
//! otherwise:                  emit (c, w),  W <- W + w,  (c, w) <- (c', w')
//! ```
//!
//! **The limit without a math library.** With `a = asin(2q - 1)` and
//! `b = 2 pi / delta`, `k^-1(k(q) + 1) = (1 + sin(a + b)) / 2`, and
//! `sin(a + b) = sin a cos b + cos a sin b` with `sin a = 2q - 1` and
//! `cos a = 2 sqrt(q (1 - q))`; the limit is 1 once `a + b >= pi / 2`, that
//! is once `2q - 1 >= cos b`. `sin b` and `cos b` are fixed by `delta` and
//! summed from their Taylor series, and `sqrt` is correctly rounded, so the
//! centroids are the same bits on every OS: no libm result decides a merge.
//!
//! **Quantile** at level `p`, `t = p N`: centroid `i`'s centre is
//! `C_i = sum_{j<i} w_j + w_i / 2`; for `C_i <= t < C_{i+1}` the read is
//! `c_i + (t - C_i) / (C_{i+1} - C_i) (c_{i+1} - c_i)`. Below the first
//! centre it interpolates from the minimum (at rank 0) to `c_1`, above the
//! last from `c_n` to the maximum (at rank `N`); one centroid reads its
//! mean. A read merges a copy of the buffer and leaves the state as it was.
//!
//! **Expected shortfall** at level `p`, by the partial-mass rule over the
//! centroids. The tail is chosen by the level, the lower one below 0.5
//! (`E[X | X <= q]`) and the upper one above it (`E[X | X >= q]`), with
//! mass `m = p N` from the smallest mean or `m = (1 - p) N` from the largest:
//!
//! ```text
//! ES_p = (sum_{i<j} w_i c_i + (m - W_{j-1}) c_j) / m
//! ```
//!
//! each centroid wholly in the tail at its mean, the boundary centroid `j`
//! split at the level, counted at only the weight the tail still needs. The
//! values keep their sign (a loss is not negated). One centroid's tail mean
//! is its mean. A heavy tail's mean is not pulled toward the largest row, as
//! the read's curve, which runs to the extremes over half a centroid's
//! weight, would pull it.

//! **Size.** Every pair of neighbours spans more than 1 in `k` together, and
//! `k` spans `delta / 2`, so at most `delta + 1` centroids remain after a merge
//! (between about `delta / 2` and `delta` in practice): 16 bytes each, plus
//! the buffer's `8 delta` rows at 16 bytes and a fixed header. The bound is
//! the compression's, never the stream's length ([`TDigest::max_bytes`]).
//! That holds for the rule in exact arithmetic. In doubles `W + w + w'`,
//! summed by centroids, can pass `N`, summed row by row, by their rounding.
//! The share is then above 1, over every limit, and each row after it too
//! light to move the sum would stay a centroid: under a decay, the rows more
//! than some 53 half-lives old, wherever they lie above the newer ones. So
//! the last of the `delta + 1` places takes all that is left, a share of the
//! weight at the rounding of 1. A read's merge of the buffered rows into a
//! copy is held to the bound as the digest's own is. Nothing moves by a bit
//! until a merge would pass the bound, in either place; from there the
//! quantiles and tail means move in their last digits, by at most `4e-14` of
//! their size over 39 such streams.
//!
//! **Rows.** A row of positive weight `w` is a centroid of weight `w`; a row
//! of weight 0 (or one that is not a positive number) is not seen and counts
//! in no clock, nor is a value that is not finite. The digest itself keeps
//! no clock and never forgets; a decay is its model's
//! ([`crate::TDigestModel`]), which enters each row at a weight that grows
//! with the clock (forward decay) and scales every held weight by the same
//! power of two now and then ([`TDigest::halve_weights`]). The merge pass
//! and every read take only ratios of weights, so a common factor changes
//! no centroid and no read.
//!
//! **Flat ends, bounded lines.** [`TDigest::each_quantile_and_tail_flat_ends`]
//! reads a level whose rank falls in the outer half of an end centroid as
//! that centroid's mean, where the plain read runs a line to the smallest or
//! largest row seen, and runs the line between two neighbours only within
//! the lighter one's half-weight of the boundary between them, reading each
//! centroid's mean elsewhere. Under a decay the extremes, and any centroid
//! of old rows, may hold weight that has all but gone, and a line to them
//! reads mass the rows no longer carry: a 0.95 quantile of 193 where the
//! weighted quantile of the rows is 1.0, a row at 1,000 thirty half-lives
//! old being the last centroid. Neighbours of equal weight read the plain
//! line. An end centroid that is one row reads that row, as the exact
//! weighted quantile does; one that holds several is at most
//! `sin^2(pi / delta)` of the weight, past every level the compression
//! resolves ([`TDigest::resolved_from`]), so a level the model takes reads
//! it only at the rounding of that edge. The same read passes over a
//! centroid whose weight the total cannot hold (`total + w == total`): its
//! rows' share is below the rounding of every rank, so the weighted
//! quantile reads past them, where the line would take the centroid's mean
//! as a knot. A decayed digest keeps such centroids until the weight
//! underflows (rows a thousand half-lives old beside new ones).
//!
//! **Error.** The `k_1` rule bounds each centroid's mass near the tails by
//! about `q (1 - q)` times a constant over `delta`, so the rank error
//! `|F(q_hat) - p|` is smallest at the tails and largest at the median. At
//! `N` = 100,000 on normal, lognormal, Student-t(3) and Pareto(2.5) streams
//! over 20 seeds, at the levels 0.01, 0.05, 0.5, 0.95 and 0.99, it was
//! measured at most 2.0e-3 at `delta` = 100 and 9.3e-4 at 200, and the tests
//! hold it under 3.8e-3 and 1.8e-3. Nearer the edges than `sin^2(pi /
//! delta) / 2` a level is not resolved at all, and is refused
//! ([`TDigest::resolved_from`]). Until the first merge the rows are read as
//! themselves.

use serde::{Deserialize, Serialize};

/// The smallest compression taken: the limit's sine and cosine of
/// `2 pi / delta` are summed from series that converge within 30 terms for
/// `2 pi / delta <= 2 pi / 10`, and under it the digest's few centroids are
/// no longer worth a sketch. No ceiling: `max_state_bytes` bounds it.
pub const MIN_COMPRESSION: f64 = 10.0;

type ReadScratch = (Vec<(f64, f64)>, Vec<(f64, f64)>);

thread_local! {
    /// The merge of a read's work space and result, kept by the thread.
    static READ_SCRATCH: std::cell::RefCell<ReadScratch> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// How far a decayed read's line between two centroids runs to each side of
/// the boundary between them, in the lighter one's weight
/// ([`TDigest::each_quantile_and_tail_flat_ends`]): a half, so a centroid
/// moves the read toward its mean over as much rank as it holds, and two
/// equal weights read the plain line from centre to centre. A larger
/// reach keeps more of the plain line between neighbours of unequal weight
/// and moves the read toward a lighter one over more rank than it holds.
pub const LINE_REACH: f64 = 0.5;

/// A merging t-digest at one compression (the module's equations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TDigest {
    /// `delta`, at least [`MIN_COMPRESSION`].
    compression: f64,
    /// `sin(2 pi / delta)` and `cos(2 pi / delta)`, from `delta` alone.
    sin_b: f64,
    cos_b: f64,
    /// The centroids `(mean, weight)`, ascending by mean.
    centroids: Vec<(f64, f64)>,
    /// The rows `(value, weight)` not yet merged, fewer than `8 delta`.
    buffer: Vec<(f64, f64)>,
    /// The smallest and largest value seen, `+inf` and `-inf` before any.
    lo: f64,
    hi: f64,
}

/// `sin x` and `cos x` from their Taylor series, `0 < x <= 2 pi / 10`: the
/// terms fall by at least `x^2 / 2 < 0.2` each, so 30 of them pass the last
/// bit; plain arithmetic, the same bits on every OS.
fn sin_cos(x: f64) -> (f64, f64) {
    let (mut s, mut c) = (0.0, 0.0);
    let mut term_s = x;
    let mut term_c = 1.0;
    let x2 = x * x;
    for n in 0..30 {
        s += term_s;
        c += term_c;
        let k = 2.0 * n as f64;
        term_s *= -x2 / ((k + 2.0) * (k + 3.0));
        term_c *= -x2 / ((k + 1.0) * (k + 2.0));
    }
    (s, c)
}

impl TDigest {
    pub fn new(compression: f64) -> Result<Self, String> {
        if !(compression >= MIN_COMPRESSION && compression.is_finite()) {
            return Err(format!(
                "TDigest: compression must be at least {MIN_COMPRESSION} and finite, but it is \
                 {compression}. Pass 100 for a rank error of at most 2.0e-3, or 200 for 9.3e-4 \
                 (twice the state), as measured at levels 0.01 to 0.99; max_state_bytes bounds \
                 how large it may be."
            ));
        }
        let (sin_b, cos_b) = sin_cos(std::f64::consts::TAU / compression);
        Ok(Self {
            compression,
            sin_b,
            cos_b,
            centroids: Vec::new(),
            buffer: Vec::new(),
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
        })
    }

    pub fn compression(&self) -> f64 {
        self.compression
    }

    /// The most centroids a merge pass leaves: `delta + 1`.
    fn most_centroids(&self) -> usize {
        (self.compression as usize).saturating_add(1)
    }

    /// The rows the buffer holds before a merge: `8 delta`.
    fn buffer_cap(&self) -> usize {
        (8.0 * self.compression) as usize
    }

    /// The most bytes a digest at `compression` can hold: the header,
    /// `delta + 1` centroids and a full buffer, 16 bytes a pair. Checked against
    /// a spec's `max_state_bytes` when the spec is built.
    pub fn max_bytes(compression: f64) -> u64 {
        // In doubles, then saturated: a compression past `2^64` saturated
        // its cast, and the `+ 1` and `16 *` that followed wrapped, so
        // `1e300` read as 72 bytes and passed every cap (review 584, M21-5).
        let pairs = compression.floor() + 1.0 + (8.0 * compression).floor();
        let bytes = std::mem::size_of::<Self>() as f64 + 16.0 * pairs;
        if bytes >= u64::MAX as f64 {
            u64::MAX
        } else {
            bytes as u64
        }
    }

    /// Refuse a compression whose fullest state is past `cap` bytes.
    pub fn check_cap(compression: f64, cap: u64) -> Result<(), String> {
        let most = Self::max_bytes(compression);
        if most > cap {
            return Err(format!(
                "TDigest: at compression {compression} a group's digest may hold {most} bytes, \
                 past {cap_w0}. Lower the compression or raise max_state_bytes.",
                cap_w0 = crate::cap_words::cap_bare(cap)
            ));
        }
        Ok(())
    }

    /// Refuse a window: `given` names the field a spec set, `None` when it
    /// set none. A window would take a row out of a centroid's mean, which a
    /// merging digest cannot. A decay is built: it scales every centroid's
    /// weight alike and leaves each mean, and the merge reads only weight
    /// ratios; the smallest and largest rows its read's end pieces ran to do
    /// not decay, so a decayed read keeps its end pieces flat
    /// ([`Self::each_quantile_and_tail_flat_ends`]; review 584, M21-8).
    /// Run once at spec build.
    pub fn check_no_span(given: Option<&str>) -> Result<(), String> {
        match given {
            None => Ok(()),
            Some(field) => Err(format!(
                "TDigest: {field} is not allowed. The t-digest here keeps no window: a window \
                 would take a row out of a centroid's mean, which a merging digest cannot. To \
                 forget, give half_life or lam, which scale every centroid's weight alike; for \
                 a hard window of rows or of the clock, use rheon.spec.ddsketch with \
                 window_rows or window_size."
            )),
        }
    }

    /// Every held weight times `2^-k`, `k >= 0`: exact for each weight that
    /// stays in the normal range, so every ratio the merge and the reads
    /// take is unchanged. A weight that falls below it rounds, and one that
    /// reaches 0 leaves with its centroid or row: it is `2^-1074` of the
    /// weight it entered with relative to the newest row, a row of no
    /// weight. With nothing left the digest is as new, its extremes too.
    pub(crate) fn halve_weights(&mut self, k: u32) {
        if k == 0 {
            return;
        }
        // In steps a double holds: `2^-k` itself is 0 past `k = 1074`.
        let mut left = k;
        while left > 0 {
            let step = left.min(1000);
            let by = f64::from_bits((1023 - u64::from(step)) << 52);
            for c in self.centroids.iter_mut().chain(self.buffer.iter_mut()) {
                c.1 *= by;
            }
            left -= step;
        }
        self.centroids.retain(|c| c.1 > 0.0);
        self.buffer.retain(|c| c.1 > 0.0);
        if self.centroids.is_empty() && self.buffer.is_empty() {
            self.reset();
        }
    }

    /// The total weight seen.
    pub fn weight(&self) -> f64 {
        self.centroids.iter().chain(&self.buffer).map(|c| c.1).sum()
    }

    /// The centroids as last merged (the buffer not folded in).
    pub fn centroids(&self) -> &[(f64, f64)] {
        &self.centroids
    }

    /// Exact buffered points when no merge has happened yet (`centroids` is
    /// empty); `None` once the first merge pass has run.
    pub(crate) fn exact_points(&self) -> Option<&[(f64, f64)]> {
        self.centroids.is_empty().then_some(self.buffer.as_slice())
    }

    /// Fold another digest at the same compression into `self`.
    pub(crate) fn merge_from(&mut self, other: &Self) -> Result<(), String> {
        if self.compression.to_bits() != other.compression.to_bits() {
            return Err(format!(
                "TDigest: cannot merge digests with different compressions ({} vs {}). \
                 Pass two digests built with the same compression.",
                self.compression, other.compression
            ));
        }
        if other.centroids.is_empty() && other.buffer.is_empty() {
            return Ok(());
        }
        self.lo = self.lo.min(other.lo);
        self.hi = self.hi.max(other.hi);
        if self.centroids.is_empty()
            && other.centroids.is_empty()
            && self.buffer.len() + other.buffer.len() < self.buffer_cap()
        {
            // Stable, so the rows of `self` stay before `other`'s equal ones.
            self.buffer.extend_from_slice(&other.buffer);
            self.buffer.sort_by(|a, b| a.0.total_cmp(&b.0));
            return Ok(());
        }
        let mut fresh =
            Vec::with_capacity(self.buffer.len() + other.centroids.len() + other.buffer.len());
        fresh.extend_from_slice(&self.buffer);
        fresh.extend_from_slice(&other.centroids);
        fresh.extend_from_slice(&other.buffer);
        self.centroids = self.merged(&mut fresh);
        self.buffer.clear();
        Ok(())
    }

    /// One row `x` of weight `w`; a weight of 0, one that is not a positive
    /// finite number, or a value that is not finite, is not seen.
    pub fn update(&mut self, x: f64, w: f64) {
        if !(x.is_finite() && w > 0.0 && w.is_finite()) {
            return;
        }
        self.lo = self.lo.min(x);
        self.hi = self.hi.max(x);
        // Grown by doubling to the cap, never past it: a full `8 delta` on a
        // group's first row held 12.8 KB of empty buffer a group at the
        // default, and a restored buffer, its capacity its length, doubled
        // past `8 delta` (review 584, M21-12).
        let cap = self.buffer_cap();
        if self.buffer.len() == self.buffer.capacity() {
            let next = (2 * self.buffer.capacity()).clamp(8, cap);
            self.buffer.reserve_exact(next - self.buffer.len());
        }
        // Kept sorted by value, a row after those equal to it: the order a
        // stable sort of the arrival order gives, so a merge pass reads the
        // same sequence, and a read walks the buffer with no sort.
        let at = self.buffer.partition_point(|e| e.0.total_cmp(&x).is_le());
        self.buffer.insert(at, (x, w));
        if self.buffer.len() >= self.buffer_cap() {
            let mut buffer = std::mem::take(&mut self.buffer);
            self.centroids = self.merged(&mut buffer);
            buffer.clear();
            self.buffer = buffer;
        }
    }

    /// `k^-1(k(q) + 1)`, as the module computes it.
    fn limit(&self, q: f64) -> f64 {
        let s = 2.0 * q - 1.0;
        if s >= self.cos_b {
            return 1.0;
        }
        let c = 2.0 * (q * (1.0 - q)).max(0.0).sqrt();
        (1.0 + s * self.cos_b + c * self.sin_b) / 2.0
    }

    /// The merge pass over the centroids and `fresh`, which it sorts.
    fn merged(&self, fresh: &mut [(f64, f64)]) -> Vec<(f64, f64)> {
        fresh.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut all = Vec::with_capacity(self.centroids.len() + fresh.len());
        let mut out = Vec::with_capacity(self.compression as usize + 1);
        self.merge_sorted_into(fresh, &mut all, &mut out);
        out
    }

    /// The merge pass over the centroids and `fresh`, already ascending by
    /// value, into `out` (cleared first), `all` being its work space: the
    /// arithmetic of [`Self::merged`], on vectors the caller keeps. The last
    /// of [`Self::most_centroids`] places takes all that is left (the
    /// module's **Size**).
    fn merge_sorted_into(
        &self,
        fresh: &[(f64, f64)],
        all: &mut Vec<(f64, f64)>,
        out: &mut Vec<(f64, f64)>,
    ) {
        all.clear();
        out.clear();
        let (mut i, mut j) = (0, 0);
        while i < self.centroids.len() && j < fresh.len() {
            if self.centroids[i].0.total_cmp(&fresh[j].0).is_le() {
                all.push(self.centroids[i]);
                i += 1;
            } else {
                all.push(fresh[j]);
                j += 1;
            }
        }
        all.extend_from_slice(&self.centroids[i..]);
        all.extend_from_slice(&fresh[j..]);
        let Some((&(mut c, mut w), rest)) = all.split_first() else {
            return;
        };
        let total: f64 = all.iter().map(|x| x.1).sum();
        let most = self.most_centroids();
        let mut before = 0.0;
        let mut q_lim = self.limit(0.0);
        for &(ci, wi) in rest {
            if (before + w + wi) / total <= q_lim || out.len() + 1 >= most {
                w += wi;
                c += (ci - c) * wi / w;
            } else {
                out.push((c, w));
                before += w;
                q_lim = self.limit(before / total);
                (c, w) = (ci, wi);
            }
        }
        out.push((c, w));
    }

    /// Run `f` on what a read walks ([`Self::read_points`]) without
    /// copying it where it is already held: the buffer while there are no
    /// centroids, the centroids while the buffer is empty, else the merge
    /// of the sorted buffer into scratch vectors this thread keeps.
    fn with_read_points<R>(&self, f: impl FnOnce(&[(f64, f64)]) -> R) -> R {
        if self.centroids.is_empty() {
            return f(&self.buffer);
        }
        if self.buffer.is_empty() {
            return f(&self.centroids);
        }
        crate::scratch::with_borrow_mut(&READ_SCRATCH, |(all, out)| {
            // The buffer is kept sorted ([`Self::update`], [`Self::has_shape`]),
            // so the sort of the merge pass would leave it as it is.
            self.merge_sorted_into(&self.buffer, all, out);
            f(out)
        })
    }

    /// The centroids with the buffer merged in, the state untouched.
    pub fn settled(&self) -> Vec<(f64, f64)> {
        if self.buffer.is_empty() {
            return self.centroids.clone();
        }
        self.merged(&mut self.buffer.clone())
    }

    /// What a read walks: until the first merge the buffer is the whole
    /// sample, held exactly, and is read as its rows, each a centroid of its
    /// own weight; compressing a copy of it threw away what the state holds
    /// (up to 2.3% off at 799 rows; review 584, M21-4). After it, the
    /// centroids with the buffer merged into a copy, as before: read beside
    /// the centroids unmerged, a buffered row whose value falls inside a
    /// heavy centroid's range is ranked before or after the whole of its
    /// mass, and the median's rank error at compression 200 on 100,000
    /// Pareto rows rose from under 1.8e-3 to 5.9e-3. The buffer is kept
    /// sorted, so the copy's merge pass sorts nothing.
    pub fn read_points(&self) -> Vec<(f64, f64)> {
        if self.centroids.is_empty() {
            return self.buffer.clone();
        }
        self.settled()
    }

    /// The estimate at level `p` in [0, 1], or `None` before any row.
    pub fn quantile(&self, p: f64) -> Option<f64> {
        Self::read(&self.read_points(), self.lo, self.hi, p)
    }

    /// The estimate at each of `levels`, from the centroids and the
    /// buffered rows as they stand.
    pub fn quantiles(&self, levels: &[f64]) -> Vec<Option<f64>> {
        let held = self.read_points();
        levels
            .iter()
            .map(|&p| Self::read(&held, self.lo, self.hi, p))
            .collect()
    }

    /// The estimate and the tail mean at each of `levels`, from the
    /// centroids and the buffered rows as they stand: the tail is the lower
    /// one below a level of 0.5 and the upper one at and above it (the
    /// median's by that convention), its mean the partial-mass rule (the
    /// module's expected shortfall), the boundary centroid's share held to
    /// its tail's side of the quantile.
    pub fn quantiles_and_tails(&self, levels: &[f64]) -> Vec<Option<(f64, f64)>> {
        let mut out = Vec::with_capacity(levels.len());
        self.each_quantile_and_tail(levels, |_, r| out.push(r));
        out
    }

    /// [`Self::quantiles_and_tails`], each read handed to `f` with its
    /// level's index, in order, nothing allocated for the read.
    pub fn each_quantile_and_tail(&self, levels: &[f64], f: impl FnMut(usize, Option<(f64, f64)>)) {
        self.each_read(levels, false, f);
    }

    /// [`Self::each_quantile_and_tail`] with the end pieces flat: a rank in
    /// the outer half of an end centroid reads that centroid's mean, not a
    /// line to the smallest or largest row seen, a line between neighbours
    /// runs only within the lighter one's half-weight of their boundary
    /// (the module's flat ends, bounded lines), and a centroid whose weight
    /// the total cannot hold is read past: the read a decayed digest takes.
    pub fn each_quantile_and_tail_flat_ends(
        &self,
        levels: &[f64],
        f: impl FnMut(usize, Option<(f64, f64)>),
    ) {
        self.each_read(levels, true, f);
    }

    fn each_read(&self, levels: &[f64], flat: bool, mut f: impl FnMut(usize, Option<(f64, f64)>)) {
        self.with_read_points(|held| {
            if !flat {
                return Self::read_levels(held, self.lo, self.hi, levels, &mut f);
            }
            // A decayed digest's centroid whose weight the total cannot hold,
            // `total + w == total`, is rows whose share is below the
            // rounding of every rank: the weighted quantile of the rows
            // reads past them. Kept, it would be a knot of the line the read
            // runs, at a mean its rows no longer weigh (a row a thousand
            // half-lives old, still subnormal, between two new ones).
            let total: f64 = held.iter().map(|c| c.1).sum();
            let weighs = |c: &(f64, f64)| total + c.1 != total;
            if held.iter().all(weighs) {
                return Self::read_flat(held, levels, &mut f);
            }
            let kept: Vec<(f64, f64)> = held.iter().copied().filter(weighs).collect();
            Self::read_flat(&kept, levels, &mut f);
        });
    }

    /// The flat-ended read: the line runs to the outer centroids' own means,
    /// and between two centroids only within the lighter one's half-weight
    /// of the boundary between them ([`Self::read_bounded`]).
    fn read_flat(
        held: &[(f64, f64)],
        levels: &[f64],
        f: &mut impl FnMut(usize, Option<(f64, f64)>),
    ) {
        for (i, &p) in levels.iter().enumerate() {
            let r =
                Self::read_bounded(held, p).and_then(|q| Some((q, Self::tail_mean(held, p, q)?)));
            f(i, r);
        }
    }

    fn read_levels(
        held: &[(f64, f64)],
        lo: f64,
        hi: f64,
        levels: &[f64],
        f: &mut impl FnMut(usize, Option<(f64, f64)>),
    ) {
        for (i, &p) in levels.iter().enumerate() {
            let r =
                Self::read(held, lo, hi, p).and_then(|q| Some((q, Self::tail_mean(held, p, q)?)));
            f(i, r);
        }
    }

    /// The smallest distance of a level from 0 or 1 that this compression
    /// resolves: half the mass the outer centroid may hold,
    /// `sin^2(pi / delta) / 2 = (1 - cos(2 pi / delta)) / 4`, from the same
    /// series as the merge's limit. A level nearer the edge than this has
    /// its rank in the outer half of the end centroid once the stream is
    /// long, where the read is a straight line from the centroid's mean to
    /// the smallest or largest row seen, not the level (review 584, M21-3).
    pub fn resolved_from(compression: f64) -> f64 {
        let (_, cos_b) = sin_cos(std::f64::consts::TAU / compression);
        (1.0 - cos_b) / 4.0
    }

    /// The tail mean at `p` in (0, 1), not 0.5, by the partial-mass rule
    /// over the centroids: the mass `m = p N` from the smallest mean below
    /// 0.5, `m = (1 - p) N` from the largest above it, each centroid wholly
    /// in the tail at its mean and the one the tail ends in at only the
    /// weight the tail still needs.
    ///
    /// `E[X | X <= q] <= q` for every distribution, so the centroid the tail
    /// ends in, which the level splits, is counted at no further in than
    /// `q`: its mean can sit on the far side of the quantile, and the tail
    /// mean with it (`q0.9999` at 95.8 beside a tail mean of 39.9 on a
    /// Pareto stream; review 584, M21-3).
    fn tail_mean(centroids: &[(f64, f64)], p: f64, q: f64) -> Option<f64> {
        centroids.first()?;
        let total: f64 = centroids.iter().map(|c| c.1).sum();
        Some(if p < 0.5 {
            Self::partial_mass(centroids.iter().copied(), p * total, |c| c.min(q))
        } else {
            Self::partial_mass(centroids.iter().rev().copied(), (1.0 - p) * total, |c| {
                c.max(q)
            })
        })
    }

    /// The mean of the first `m` of weight of `centroids`, the last one
    /// counted in part, at `side` of its mean.
    fn partial_mass(
        centroids: impl Iterator<Item = (f64, f64)>,
        m: f64,
        side: impl Fn(f64) -> f64,
    ) -> f64 {
        let (mut before, mut sum) = (0.0, 0.0);
        for (c, w) in centroids {
            if before + w >= m {
                return (sum + (m - before) * side(c)) / m;
            }
            before += w;
            sum += w * c;
        }
        sum / before
    }

    /// The module's read at `p` from `centroids`, `lo` and `hi`.
    fn read(centroids: &[(f64, f64)], lo: f64, hi: f64, p: f64) -> Option<f64> {
        let (&(first, w_first), &(last, w_last)) = (centroids.first()?, centroids.last()?);
        if centroids.len() == 1 {
            return Some(first);
        }
        let total: f64 = centroids.iter().map(|c| c.1).sum();
        let t = p * total;
        if t < w_first / 2.0 {
            return Some(lo + (first - lo) * t / (w_first / 2.0));
        }
        if t > total - w_last / 2.0 {
            let r = total - t;
            return Some(hi - (hi - last) * r / (w_last / 2.0));
        }
        let mut centre = w_first / 2.0;
        for pair in centroids.windows(2) {
            let ((c0, w0), (c1, w1)) = (pair[0], pair[1]);
            let next = centre + w0 / 2.0 + w1 / 2.0;
            if t < next {
                let f = (t - centre) / (next - centre);
                return Some(c0 + f * (c1 - c0));
            }
            centre = next;
        }
        Some(last)
    }

    /// The decayed read at `p`: each centroid's mean over its own weight,
    /// and a line between two neighbours only within `min(w_i, w_{i+1}) / 2`
    /// of the boundary between them, `B = C_i + w_i / 2` with `C_i` the
    /// centroid's centre of rank. Two neighbours of equal weight give the
    /// plain read's line from centre to centre, the same bits; a neighbour
    /// far lighter than the other is a step, as the weighted quantile of
    /// the rows is between two values one of which holds next to no weight.
    /// So no read runs a line to a centroid whose rows have all but decayed
    /// away (a row 30 half-lives old beside new ones), at the ends or
    /// inside, and the outer half of an end centroid reads its mean. It
    /// generalises the reference digest's treatment of a centroid of one
    /// row, read as a point, to the lighter neighbour's weight
    /// ([`LINE_REACH`]).
    fn read_bounded(centroids: &[(f64, f64)], p: f64) -> Option<f64> {
        let (&(first, w_first), &(last, w_last)) = (centroids.first()?, centroids.last()?);
        if centroids.len() == 1 {
            return Some(first);
        }
        let total: f64 = centroids.iter().map(|c| c.1).sum();
        let t = p * total;
        if t <= w_first / 2.0 {
            return Some(first);
        }
        if t >= total - w_last / 2.0 {
            return Some(last);
        }
        let mut centre = w_first / 2.0;
        for pair in centroids.windows(2) {
            let ((c0, w0), (c1, w1)) = (pair[0], pair[1]);
            let next = centre + w0 / 2.0 + w1 / 2.0;
            if t < next {
                // The line's ends: from the lighter one's side of the
                // boundary, `w0 <= w1` keeps the plain read's start and
                // `w1 <= w0` its end, so equal weights are its line.
                // The line's ends: `LINE_REACH` of the lighter weight to
                // each side of the boundary, or the centre where that is
                // past it, so two equal weights are the plain read's line
                // from centre to centre, the same bits.
                let reach = LINE_REACH * w0.min(w1);
                let boundary = centre + w0 / 2.0;
                let from = if 2.0 * reach >= w0 {
                    centre
                } else {
                    boundary - reach
                };
                let to = if 2.0 * reach >= w1 {
                    next
                } else {
                    boundary + reach
                };
                if t <= from {
                    return Some(c0);
                }
                if t >= to {
                    return Some(c1);
                }
                let f = (t - from) / (to - from);
                return Some(c0 + f * (c1 - c0));
            }
            centre = next;
        }
        Some(last)
    }

    /// Back to no rows, at the same compression.
    pub fn reset(&mut self) {
        self.centroids = Vec::new();
        self.buffer = Vec::new();
        self.lo = f64::INFINITY;
        self.hi = f64::NEG_INFINITY;
    }

    /// Whether a restored state has the shape [`Self::new`] and
    /// [`Self::update`] give it: a compression in range with its own sine
    /// and cosine, at most `delta + 1` centroids ascending with positive finite
    /// weights, a buffer short of full, and every value within the extremes.
    pub fn has_shape(&self) -> bool {
        self.has_shape_within(self.most_centroids())
    }

    /// Compress a loaded digest of more than [`Self::most_centroids`], which
    /// releases to 2.2.0 saved where the weights' rounding stopped the merge
    /// (the module's **Size**). One that is damaged otherwise is left for
    /// [`Self::has_shape`] to refuse, since a merge could hide its damage.
    pub(crate) fn cut_loaded(&mut self) {
        if self.centroids.len() > self.most_centroids() && self.has_shape_within(usize::MAX) {
            self.centroids = self.merged(&mut []);
        }
    }

    /// [`Self::has_shape`], of at most `most` centroids.
    fn has_shape_within(&self, most: usize) -> bool {
        let Ok(fresh) = Self::new(self.compression) else {
            return false;
        };
        let within = |v: f64| v >= self.lo && v <= self.hi;
        fresh.sin_b.to_bits() == self.sin_b.to_bits()
            && fresh.cos_b.to_bits() == self.cos_b.to_bits()
            && self.centroids.len() <= most
            && self.buffer.len() < self.buffer_cap()
            && self.centroids.windows(2).all(|p| p[0].0 <= p[1].0)
            && self
                .buffer
                .windows(2)
                .all(|p| p[0].0.total_cmp(&p[1].0).is_le())
            && self
                .centroids
                .iter()
                .chain(&self.buffer)
                .all(|&(v, w)| within(v) && w > 0.0 && w.is_finite())
    }

    /// The bytes this digest takes: its fields and what each vector has
    /// allocated.
    pub fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + (self.centroids.capacity() + self.buffer.capacity()) * 16
    }
}

#[cfg(test)]
pub(crate) mod bound_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod tests;
