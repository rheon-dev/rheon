//! Shared dense solves: Cholesky via `faer` with a jittered-diagonal fallback
//! (docs/PLAN.md §7). Never NaN silently; callers count `solve_failures`.
//!
//! Every factorization, solve and eigendecomposition here gives the same
//! bits in a rayon pool of any size (docs/PLAN.md task 231). faer's own
//! calls run at its global parallelism, `Par::rayon(0)`, which is the size
//! of the current pool, and from `k = 512` a solve with one right-hand side
//! and an eigendecomposition followed it: a wide `ewridge` gave other
//! coefficients under another `RHEON_MAX_THREADS`, or on a machine
//! with another core count. So the Cholesky factorization walks faer's own
//! blocked steps with each step's parallel work cut into
//! [`crate::pieces`], fixed by `k` alone, and the triangular solves take
//! their right-hand sides in bands fixed by their count; each piece is one
//! sequential faer call, on the pool's threads. The eigensolver has no such
//! cut, and runs at a fixed parallel degree ([`EIGEN_DEGREE`]).

use std::cmp::Ordering;
use std::sync::OnceLock;

use faer::Conj;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt;
use faer::prelude::*;
use faer::reborrow::{Reborrow, ReborrowMut};

use crate::pieces::{LEAF, TILE, col_parts, spread, syrk_lower_cut};
use serde::{Deserialize, Serialize};

/// The diagonal jitters tried in turn, as multiples of `trace/k`: `A` as
/// given first, then escalating.
const JITTER: [f64; 5] = [0.0, 1e-12, 1e-9, 1e-6, 1e-3];

/// The rungs [`FactorWork::factor_judged`] climbs past a system as given:
/// [`JITTER`]'s own, past its first, each a multiple of every column's own
/// diagonal entry rather than of `trace/k`. In the system scaled to a unit
/// diagonal a rung is the plain ridge `eps · I`, so what it solves does not
/// depend on the columns' units. A share of the mean diagonal does: beside
/// two equal columns of variance 1, `1e-12 · trace/k` is some fifty times
/// the whole variance of a column of scale `1e-7`, and shrank its
/// identified coefficient to a fiftieth.
pub(crate) const RAISE: [f64; 4] = [JITTER[1], JITTER[2], JITTER[3], JITTER[4]];

/// What rung `eps` of [`RAISE`] adds to each entry of the diagonal
/// `diag(0..k)`: `eps · a_ii`, or `eps` times the mean of the entries that
/// are finite and above 0 where `a_ii` is not one of them (a column with no
/// spread), 1 standing for that mean where there is none.
pub(crate) fn raises(k: usize, diag: impl Fn(usize) -> f64, eps: f64) -> impl Iterator<Item = f64> {
    let usable = |v: f64| v > 0.0 && v.is_finite();
    let count = (0..k).filter(|&i| usable(diag(i))).count();
    let base = if count == 0 {
        1.0
    } else {
        // Each over the count first, so that a sum past the largest double
        // stays a number.
        (0..k)
            .map(&diag)
            .filter(|&v| usable(v))
            .map(|v| v / count as f64)
            .sum()
    };
    (0..k).map(move |i| {
        let v = diag(i);
        eps * if usable(v) { v } else { base }
    })
}

/// The jitter ladder, once for every solve here: factorize `A` (row-major
/// `k*k`) as given, then with `eps · trace/k` added to the diagonal for each
/// `eps` in [`JITTER`], returning the lower factor `L` (`L Lᵀ` the matrix
/// factorized, zeros above the diagonal), the attempts it took and the
/// jitter, or `None` if every rung fails. It was written out twice, in
/// [`solve_spd`] and [`SpdFactor::of`], identical and free to drift apart
/// (review 2026-09-12, D2).
///
/// Each rung is `faer`'s `Mat::llt(Side::Lower)` step for step -- the lower
/// triangle of the matrix copied over zeros, factorized in place, the strict
/// upper triangle zeroed -- so the factor is faer's sequential one to the
/// bit on aarch64, cut so that a pool of any size gives the same bits
/// ([`cholesky_in_place`]); it is held as a matrix of its own so that
/// [`SpdFactor::updated`] can move it in place, which `faer`'s `Llt` does
/// not allow.
fn factorize(a: &[f64], k: usize) -> Option<(Mat<f64>, u32, f64)> {
    let threads = crate::pieces::degree();
    for (attempts, jitter) in rungs(a, k) {
        let mut l = Mat::from_fn(k, k, move |i, j| rung_entry(a, k, jitter, i, j));
        if cholesky_in_place(l.as_mut(), threads, (LEAF, TILE), None).is_ok() {
            clear_upper(&mut l);
            return Some((l, attempts, jitter));
        }
    }
    None
}

/// [`factorize`] into `l`, a matrix the caller keeps, with faer's scratch
/// in `work`: `L` and the attempts and jitter it returns, to the bit, since
/// each rung writes every entry `Mat::from_fn` would and factorizes the
/// same matrix in place. A matrix of another order is made afresh, as
/// [`factorize`] makes its own (a kept one of the same order has the layout
/// a fresh one has, its columns at the same stride). `None` if every rung
/// fails, `l` left holding the last rung's attempt.
///
/// [`factorize`] keeps its own shape, a matrix and a scratch made for each
/// rung, rather than calling this with new ones: through this, a caller
/// that kept neither ran 113 instructions more a row in `hmm` and 56 in
/// `deco` on x86, and timed 2-16% slower there (task 298). The two share
/// the ladder ([`rungs`]) and each rung's entries.
fn factorize_into(
    a: &[f64],
    k: usize,
    l: &mut Mat<f64>,
    work: &mut CholWork,
) -> Option<(u32, f64)> {
    let threads = crate::pieces::degree();
    for (attempts, jitter) in rungs(a, k) {
        if l.nrows() == k && l.ncols() == k {
            for j in 0..k {
                for (i, v) in l.col_as_slice_mut(j).iter_mut().enumerate() {
                    *v = rung_entry(a, k, jitter, i, j);
                }
            }
        } else {
            *l = Mat::from_fn(k, k, move |i, j| rung_entry(a, k, jitter, i, j));
        }
        if cholesky_in_place(l.as_mut(), threads, (LEAF, TILE), Some(&mut *work)).is_ok() {
            clear_upper(l);
            return Some((attempts, jitter));
        }
    }
    None
}

/// [`factorize_into`] of `C + ridge·I` with `C` given as its lower triangle
/// packed row by row ([`crate::LowerTriangle::packed`]), with no square laid
/// out first: each rung's entries are the ones [`factorize_into`] writes from
/// the ridged square ([`crate::LowerTriangle::ridged_lower_into`]) -- `c_ij +
/// 0.0` below the diagonal, `(c_ii + ridge) + jitter` on it, zeros above, the
/// same trace -- written straight into `l` in the same order, so `L` and the
/// attempts and jitter it returns are the square's, to the bit. The square
/// was a copy of the triangle that the rung's fill read once and then left.
fn factorize_ridged_into(
    c: &[f64],
    ridge: f64,
    k: usize,
    l: &mut Mat<f64>,
    work: &mut CholWork,
) -> Option<(u32, f64)> {
    debug_assert_eq!(c.len(), crate::ewcov::row_at(k));
    let diag = |i: usize| c[crate::ewcov::row_at(i) + i] + ridge;
    let trace: f64 = (0..k).map(diag).sum();
    let base = jitter_base(trace, k, diag);
    let threads = crate::pieces::degree();
    for (attempts, &eps) in JITTER.iter().enumerate() {
        let jitter = jitter_of(base, eps);
        if l.nrows() == k && l.ncols() == k {
            for j in 0..k {
                let col = l.col_as_slice_mut(j);
                let (above, rest) = col.split_at_mut(j);
                above.fill(0.0);
                rest[0] = diag(j) + jitter;
                // Entry `(i, j)` is at `row_at(i) + j`, and row `i + 1`
                // starts `i + 1` after row `i`.
                let mut at = crate::ewcov::row_at(j + 1) + j;
                for (i, v) in (j + 1..).zip(&mut rest[1..]) {
                    *v = c[at] + 0.0;
                    at += i + 1;
                }
            }
        } else {
            *l = Mat::from_fn(k, k, |i, j| match i.cmp(&j) {
                Ordering::Less => 0.0,
                Ordering::Equal => diag(i) + jitter,
                Ordering::Greater => c[crate::ewcov::row_at(i) + j] + 0.0,
            });
        }
        if cholesky_in_place(l.as_mut(), threads, (LEAF, TILE), Some(&mut *work)).is_ok() {
            clear_upper(l);
            return Some((attempts as u32, jitter));
        }
    }
    None
}

/// [`factorize_ridged_into`] of `m·C + diag(add)`, `C` its lower triangle
/// packed row by row: the matrix a state reads under stabilized forgetting
/// ([`crate::hmm`]), its data's co-moments shrunk toward a diagonal prior.
/// Each rung's entries are `m·c_ij` below the diagonal and `(m·c_ii +
/// add_i) + jitter` on it, written straight into `l`.
fn factorize_shrunk_into(
    c: &[f64],
    m: f64,
    add: &[f64],
    k: usize,
    l: &mut Mat<f64>,
    work: &mut CholWork,
) -> Option<(u32, f64)> {
    debug_assert_eq!(c.len(), crate::ewcov::row_at(k));
    debug_assert_eq!(add.len(), k);
    let diag = |i: usize| m * c[crate::ewcov::row_at(i) + i] + add[i];
    let trace: f64 = (0..k).map(diag).sum();
    let base = jitter_base(trace, k, diag);
    let threads = crate::pieces::degree();
    if !(l.nrows() == k && l.ncols() == k) {
        *l = Mat::zeros(k, k);
    }
    for (attempts, &eps) in JITTER.iter().enumerate() {
        let jitter = jitter_of(base, eps);
        for j in 0..k {
            let col = l.col_as_slice_mut(j);
            let (above, rest) = col.split_at_mut(j);
            above.fill(0.0);
            rest[0] = diag(j) + jitter;
            let mut at = crate::ewcov::row_at(j + 1) + j;
            for (i, v) in (j + 1..).zip(&mut rest[1..]) {
                *v = m * c[at];
                at += i + 1;
            }
        }
        if cholesky_in_place(l.as_mut(), threads, (LEAF, TILE), Some(&mut *work)).is_ok() {
            clear_upper(l);
            return Some((attempts as u32, jitter));
        }
    }
    None
}

/// [`factorize_shrunk_into`] toward a full matrix: `m·C + R·G·R`, `R =
/// diag(r)`, with `C` and `G` each a lower triangle packed row by row. The
/// matrix a state reads under stabilized forgetting toward a prior of its
/// own shape `G` ([`crate::hmm`]): each rung's entries are `m·c_ij +
/// (r_i·r_j)·g_ij`, the jitter added to the diagonal's last.
fn factorize_shrunk_toward_into(
    c: &[f64],
    m: f64,
    r: &[f64],
    g: &[f64],
    k: usize,
    l: &mut Mat<f64>,
    work: &mut CholWork,
) -> Option<(u32, f64)> {
    debug_assert_eq!(c.len(), crate::ewcov::row_at(k));
    debug_assert_eq!(g.len(), crate::ewcov::row_at(k));
    debug_assert_eq!(r.len(), k);
    let entry = |i: usize, j: usize| {
        let at = crate::ewcov::row_at(i) + j;
        m * c[at] + (r[i] * r[j]) * g[at]
    };
    let trace: f64 = (0..k).map(|i| entry(i, i)).sum();
    let base = jitter_base(trace, k, |i| entry(i, i));
    let threads = crate::pieces::degree();
    if !(l.nrows() == k && l.ncols() == k) {
        *l = Mat::zeros(k, k);
    }
    for (attempts, &eps) in JITTER.iter().enumerate() {
        let jitter = jitter_of(base, eps);
        for j in 0..k {
            let col = l.col_as_slice_mut(j);
            let (above, rest) = col.split_at_mut(j);
            above.fill(0.0);
            rest[0] = entry(j, j) + jitter;
            for (i, v) in (j + 1..).zip(&mut rest[1..]) {
                *v = entry(i, j);
            }
        }
        if cholesky_in_place(l.as_mut(), threads, (LEAF, TILE), Some(&mut *work)).is_ok() {
            clear_upper(l);
            return Some((attempts as u32, jitter));
        }
    }
    None
}

/// [`factorize_shrunk_into`] toward a full matrix at one scale: `m·C + a·T`,
/// with `C` and `T` each a lower triangle packed row by row. The matrix a
/// state reads under stabilized forgetting toward the pooled within-state
/// covariance `T = P₀·Ψ` ([`crate::hmm`]): each rung's entries are `m·c_ij +
/// a·t_ij`, the jitter added to the diagonal's last.
fn factorize_shrunk_plus_into(
    c: &[f64],
    m: f64,
    a: f64,
    t: &[f64],
    k: usize,
    l: &mut Mat<f64>,
    work: &mut CholWork,
) -> Option<(u32, f64)> {
    debug_assert_eq!(c.len(), crate::ewcov::row_at(k));
    debug_assert_eq!(t.len(), crate::ewcov::row_at(k));
    let entry = |at: usize| m * c[at] + a * t[at];
    let diag = |i: usize| entry(crate::ewcov::row_at(i) + i);
    let trace: f64 = (0..k).map(diag).sum();
    let base = jitter_base(trace, k, diag);
    let threads = crate::pieces::degree();
    if !(l.nrows() == k && l.ncols() == k) {
        *l = Mat::zeros(k, k);
    }
    for (attempts, &eps) in JITTER.iter().enumerate() {
        let jitter = jitter_of(base, eps);
        for j in 0..k {
            let col = l.col_as_slice_mut(j);
            let (above, rest) = col.split_at_mut(j);
            above.fill(0.0);
            rest[0] = diag(j) + jitter;
            let mut at = crate::ewcov::row_at(j + 1) + j;
            for (i, v) in (j + 1..).zip(&mut rest[1..]) {
                *v = entry(at);
                at += i + 1;
            }
        }
        if cholesky_in_place(l.as_mut(), threads, (LEAF, TILE), Some(&mut *work)).is_ok() {
            clear_upper(l);
            return Some((attempts as u32, jitter));
        }
    }
    None
}

/// The jitters' base, the mean diagonal `trace/k`, from the diagonal's
/// sum `trace`: read as 1 where the trace is not positive, and as the sum
/// of each entry over `k` where the trace is past the largest double
/// (`diag(1e308, 1e308)`), whose infinite base made the first rung's `0 ·
/// ∞` NaN and failed every rung (review 2026-11-23, SOLVE-1). A finite
/// trace keeps its bits.
#[inline(always)]
fn jitter_base(trace: f64, k: usize, diag: impl Fn(usize) -> f64) -> f64 {
    if trace > 0.0 && trace.is_finite() {
        trace / k as f64
    } else if trace > 0.0 {
        (0..k).map(|i| diag(i) / k as f64).sum()
    } else {
        1.0
    }
}

/// The jitter [`factorize`]'s ladder settles on for a diagonal matrix whose
/// entries are `diag(0..k)`: a diagonal matrix factorizes exactly when every
/// entry is above 0, so this is the first rung's that makes them so, the
/// same `eps · trace/k` the ladder adds, or `None` where none does. For a
/// caller that keeps only the diagonal (`ew_class`'s `"diag"`), so it takes
/// the jitter `"full"` and `"tied"` take (review 2026-11-23, COV-3).
pub(crate) fn diagonal_jitter(k: usize, diag: impl Fn(usize) -> f64) -> Option<f64> {
    let trace: f64 = (0..k).map(&diag).sum();
    let base = jitter_base(trace, k, &diag);
    JITTER
        .iter()
        .map(|&eps| jitter_of(base, eps))
        .find(|&j| (0..k).all(|i| diag(i) + j > 0.0))
}

/// Rung `eps`'s jitter on `base`: none on the first rung, whatever the
/// base.
#[inline(always)]
fn jitter_of(base: f64, eps: f64) -> f64 {
    if eps == 0.0 { 0.0 } else { base * eps }
}

/// The ladder [`factorize`] and [`factorize_into`] climb: the attempts so
/// far and the jitter `eps · trace/k` (`trace/k` read as 1 where the trace
/// is not positive) for each `eps` in [`JITTER`] in turn; each caller
/// factorizes rung after rung until one gives its factor, so the rung is
/// compiled in the caller's own loop. It was a function handed each rung
/// as a closure, and the closure compiled out of line
/// (`factorize::{closure#0}`), its matrix built by an out-of-line
/// `Mat::from_fn` beside it: on x86 that was 12,558 instructions more a
/// bench block in `ewridge_k5` and 62,652 in `ewridge_k20`, which went
/// through `factorize` then (task 301). Each rung's `Mat::from_fn` takes
/// `a`, `k` and the jitter by value (`move`): by reference, their addresses
/// passed to that call kept them in memory, and `factorize_into`'s loop
/// read `k` and the jitter back from the stack for every entry, 0.6% more
/// instructions in `ew_class`'s block on arm64.
#[inline(always)]
fn rungs(a: &[f64], k: usize) -> impl Iterator<Item = (u32, f64)> {
    debug_assert_eq!(a.len(), k * k);
    let trace: f64 = (0..k).map(|i| a[i * k + i]).sum();
    let base = jitter_base(trace, k, |i| a[i * k + i]);
    JITTER
        .iter()
        .enumerate()
        .map(move |(attempts, &eps)| (attempts as u32, jitter_of(base, eps)))
}

/// Entry `(i, j)` of a rung's matrix: `A`'s lower triangle, `jitter` added
/// to the diagonal, over zeros.
#[inline(always)]
fn rung_entry(a: &[f64], k: usize, jitter: f64, i: usize, j: usize) -> f64 {
    match i.cmp(&j) {
        Ordering::Less => 0.0,
        _ => a[i * k + j] + if i == j { jitter } else { 0.0 },
    }
}

/// Zero the strict upper triangle of a factorized rung, which faer leaves
/// holding the matrix's entries.
#[inline(always)]
fn clear_upper(l: &mut Mat<f64>) {
    for j in 1..l.ncols() {
        for i in 0..j {
            l[(i, j)] = 0.0;
        }
    }
}

/// faer's scratch for [`cholesky_seq`], kept between factorizations by a
/// caller that factorizes often ([`SpdFactor::of_in`]): made on first use,
/// and made again only for a larger requirement than the one it holds.
/// Each call writes the scratch before reading it. It holds nothing a
/// caller reads, so a copy is empty and it shows nothing.
#[derive(Default)]
pub(crate) struct CholWork(Option<(MemBuffer, StackReq)>);

impl CholWork {
    /// A stack of at least `req`, the kept one where it is large enough.
    fn stack(&mut self, req: StackReq) -> &mut MemStack {
        if self
            .0
            .as_ref()
            .is_none_or(|(_, held)| held.or(req) != *held)
        {
            self.0 = Some((MemBuffer::new(req), req));
        }
        let (mem, _) = self.0.as_mut().expect("the buffer is made above");
        MemStack::new(mem)
    }
}

impl Clone for CholWork {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for CholWork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CholWork")
    }
}

/// The working space of a caller that factorizes on every row and drops
/// each factor soon after ([`crate::Hmm`]'s and [`crate::EwClass`]'s factor
/// caches, [`crate::Deco`]'s block matrix, [`crate::Bocpd`]'s runs,
/// [`crate::EwRidge`]'s solves): faer's scratch ([`CholWork`]) and the
/// factors it has done with, each written over by a later factorization of its order
/// ([`SpdFactor::of_in`]), so a factor of an order it has held allocates
/// nothing. A factor is [`SpdFactor::of`]'s, to the bit. It holds nothing a
/// caller reads: a copy is empty, two are equal, and it shows nothing. The
/// caller bounds what it keeps, giving back no more factors than it takes.
#[derive(Default)]
pub(crate) struct FactorWork {
    chol: CholWork,
    pub(crate) spares: Vec<SpdFactor>,
}

/// What [`FactorWork::factor_judged`] made of a system.
#[derive(Debug)]
pub(crate) struct Judged {
    /// The factor of the first system that factorized and carries a digit,
    /// or `None` where none did.
    pub(crate) factor: Option<SpdFactor>,
    /// The rung of [`RAISE`] that system was raised by ([`raises`]), 0 for
    /// the system as given.
    pub(crate) raise: f64,
    /// The systems refused before it, by the factorization or by the
    /// condition test.
    pub(crate) refused: u32,
    /// Whether any system factorized: with no `factor`, whether the systems
    /// were past the limit or not positive definite at all.
    pub(crate) factorized: bool,
}

impl FactorWork {
    /// [`SpdFactor::of`] of `a` (row-major `k*k`), written over a kept
    /// factor of order `k` where there is one.
    pub(crate) fn factor(&mut self, a: &[f64], k: usize) -> Option<SpdFactor> {
        let spare = self.spare(k);
        SpdFactor::of_in(a, k, spare, &mut self.chol)
    }

    /// [`Self::factor`]'s first rung alone: the factor of `a` with nothing
    /// added to its diagonal, which is [`Self::factor`]'s to the bit
    /// wherever that one needed no jitter, or `None` where `a` does not
    /// factorize. The matrix a failed one was written into is kept.
    pub(crate) fn factor_as_given(&mut self, a: &[f64], k: usize) -> Option<SpdFactor> {
        let mut l = self.spare(k).map_or_else(Mat::new, |f| f.l);
        let fits = factorize_as_given(a, k, &mut l, &mut self.chol);
        let f = SpdFactor {
            l,
            log_det: OnceLock::new(),
            attempts: 0,
            jitter: 0.0,
            moves: 0,
        };
        if fits {
            return Some(f);
        }
        self.give(f);
        None
    }

    /// The factor of `a` where it factorizes as given and its solve carries
    /// a digit ([`SpdFactor::carries_no_digit_over`], `over` as it takes
    /// it); refused either way, the factor of the first of [`RAISE`]'s
    /// systems, `a` with [`raises`] on its diagonal, that factorizes and
    /// carries a digit by the same test.
    ///
    /// A system singular up to its rounding is refused as given in either
    /// way, and which one is decided by how the rounding of its last pivots
    /// fell: at 0 or below, the factorization fails; above, it succeeds and
    /// the test refuses it. So the two take one path, or a design with an
    /// exact dependence is served on one row and withheld on the next. Each
    /// rung is judged as the system it solves: a rung past the limit, as
    /// `1e-12` is from about 32 columns, is refused as `a` was and the next
    /// one tried.
    ///
    /// `raised` is the space a rung's system is written in, untouched where
    /// `a` is solved as given. A refused factor is kept to be written over.
    #[inline]
    pub(crate) fn factor_judged(
        &mut self,
        a: &[f64],
        k: usize,
        over: Option<OverMoments>,
        raised: &mut Vec<f64>,
    ) -> Judged {
        let mut factorized = false;
        if let Some(f) = self.factor_as_given(a, k) {
            if !f.carries_no_digit_over(a, over) {
                return Judged {
                    factor: Some(f),
                    raise: 0.0,
                    refused: 0,
                    factorized: true,
                };
            }
            self.give(f);
            factorized = true;
        }
        self.climb(a, k, factorized, raised)
    }

    /// [`Self::factor_judged`] past the system as given, which was refused:
    /// `factorized` says whether it factorized.
    #[cold]
    #[inline(never)]
    fn climb(
        &mut self,
        a: &[f64],
        k: usize,
        mut factorized: bool,
        raised: &mut Vec<f64>,
    ) -> Judged {
        raised.clear();
        raised.extend_from_slice(a);
        for (eps, refused) in RAISE.into_iter().zip(1..) {
            for (i, add) in raises(k, |i| a[i * k + i], eps).enumerate() {
                raised[i * k + i] = a[i * k + i] + add;
            }
            if let Some(f) = self.factor_as_given(raised, k) {
                if !f.carries_no_digit(raised) {
                    return Judged {
                        factor: Some(f),
                        raise: eps,
                        refused,
                        factorized: true,
                    };
                }
                self.give(f);
                factorized = true;
            }
        }
        Judged {
            factor: None,
            raise: 0.0,
            refused: 1 + RAISE.len() as u32,
            factorized,
        }
    }

    /// [`Self::factor`] of `C + ridge·I`, `C` given as its lower triangle
    /// packed row by row ([`crate::LowerTriangle::packed`]): the factor of
    /// the ridged square ([`crate::LowerTriangle::ridged_lower_into`]), to
    /// the bit, with no square laid out.
    pub(crate) fn factor_ridged(&mut self, c: &[f64], ridge: f64, k: usize) -> Option<SpdFactor> {
        let spare = self.spare(k);
        SpdFactor::of_ridged_in(c, ridge, k, spare, &mut self.chol)
    }

    /// [`Self::factor`] of `m·C + diag(add)`, `C` given as its lower
    /// triangle packed row by row ([`factorize_shrunk_into`]).
    #[inline(never)]
    pub(crate) fn factor_shrunk(
        &mut self,
        c: &[f64],
        m: f64,
        add: &[f64],
        k: usize,
    ) -> Option<SpdFactor> {
        let spare = self
            .spares
            .iter()
            .position(|f| f.order() == k)
            .map(|i| self.spares.swap_remove(i));
        let mut l = spare.map_or_else(Mat::new, |f| f.l);
        let (attempts, jitter) = factorize_shrunk_into(c, m, add, k, &mut l, &mut self.chol)?;
        Some(SpdFactor {
            l,
            log_det: OnceLock::new(),
            attempts,
            jitter,
            moves: 0,
        })
    }

    /// [`Self::factor`] of `m·C + R·G·R`, `R = diag(r)`, `C` and `G` each a
    /// lower triangle packed row by row ([`factorize_shrunk_toward_into`]).
    #[inline(never)]
    pub(crate) fn factor_shrunk_toward(
        &mut self,
        c: &[f64],
        m: f64,
        r: &[f64],
        g: &[f64],
        k: usize,
    ) -> Option<SpdFactor> {
        let mut l = self.spare(k).map_or_else(Mat::new, |f| f.l);
        let (attempts, jitter) =
            factorize_shrunk_toward_into(c, m, r, g, k, &mut l, &mut self.chol)?;
        Some(SpdFactor {
            l,
            log_det: OnceLock::new(),
            attempts,
            jitter,
            moves: 0,
        })
    }

    /// [`Self::factor`] of `m·C + a·T`, `C` and `T` each a lower triangle
    /// packed row by row ([`factorize_shrunk_plus_into`]).
    #[inline(never)]
    pub(crate) fn factor_shrunk_plus(
        &mut self,
        c: &[f64],
        m: f64,
        a: f64,
        t: &[f64],
        k: usize,
    ) -> Option<SpdFactor> {
        let mut l = self.spare(k).map_or_else(Mat::new, |f| f.l);
        let (attempts, jitter) = factorize_shrunk_plus_into(c, m, a, t, k, &mut l, &mut self.chol)?;
        Some(SpdFactor {
            l,
            log_det: OnceLock::new(),
            attempts,
            jitter,
            moves: 0,
        })
    }

    /// `f` made the factor of its matrix with `diag(add)` added,
    /// `L' L'ᵀ = L Lᵀ + diag(add)`: the lower triangle of `L Lᵀ` laid out
    /// column by column (`k³/6` products, column `j`'s a run of
    /// `out[j.., j] += L[j, t]·L[j.., t]` over contiguous entries for each
    /// `t <= j`), the diagonal added, and that factorized in place (`k³/6`
    /// more), in a
    /// kept matrix that then changes places with `f`'s. A diagonal added
    /// coordinate by coordinate, a rank-one update along each axis, costs
    /// `2(k − j)²` products each, `2k³/3` in all, in rotations that do not
    /// vectorize. `false`, with `f` unmoved, where the sum has a pivot that
    /// is not a positive finite number (an `add` below what the matrix
    /// holds on that coordinate), or an entry that is not finite.
    #[inline(never)]
    pub(crate) fn refactor_shifted(&mut self, f: &mut SpdFactor, add: &[f64]) -> bool {
        if add.len() != f.order() {
            return false;
        }
        self.refactor_with(f, |j, dst| dst[0] += add[j])
    }

    /// [`Self::refactor_shifted`] by a full symmetric matrix, `L' L'ᵀ =
    /// L Lᵀ + A`, `A` given as its lower triangle packed row by row: the
    /// same `k³/6` products and factorization, with `k²/2` sums for `A`
    /// where the diagonal took `k`. `false`, with `f` unmoved, as there.
    #[inline(never)]
    pub(crate) fn refactor_shifted_full(&mut self, f: &mut SpdFactor, add: &[f64]) -> bool {
        if add.len() != crate::ewcov::row_at(f.order()) {
            return false;
        }
        self.refactor_with(f, |j, dst| {
            // Entry `(i, j)` is at `row_at(i) + j`; row `i + 1` starts
            // `i + 1` after row `i`.
            let mut at = crate::ewcov::row_at(j) + j;
            for (i, v) in (j..).zip(dst.iter_mut()) {
                *v += add[at];
                at += i + 1;
            }
        })
    }

    /// The body of [`Self::refactor_shifted`]: column `j` of `L Lᵀ` from
    /// its diagonal down, then `shift(j, column)`, then the factorization.
    #[inline(always)]
    fn refactor_with(&mut self, f: &mut SpdFactor, shift: impl Fn(usize, &mut [f64])) -> bool {
        let k = f.order();
        let mut out = self.spare(k).map_or_else(Mat::new, |s| s.l);
        if !(out.nrows() == k && out.ncols() == k) {
            out = Mat::zeros(k, k);
        }
        // Column `j` of the sum from its diagonal down: `L`'s columns `t`
        // up to `j`, each from row `j` down, by row `j`'s entry there; four
        // columns a pass, so a pass over the column's short run does four
        // columns' work. The products are added in the order of `t`, one at
        // a time, and the diagonal's shift last.
        for j in 0..k {
            let n = k - j;
            let col = out.col_as_slice_mut(j);
            col.fill(0.0);
            let dst = &mut col[j..][..n];
            let mut t = 0;
            while t + 4 <= j + 1 {
                let c = [
                    f.l[(j, t)],
                    f.l[(j, t + 1)],
                    f.l[(j, t + 2)],
                    f.l[(j, t + 3)],
                ];
                let a0 = &f.l.col_as_slice(t)[j..][..n];
                let a1 = &f.l.col_as_slice(t + 1)[j..][..n];
                let a2 = &f.l.col_as_slice(t + 2)[j..][..n];
                let a3 = &f.l.col_as_slice(t + 3)[j..][..n];
                for i in 0..n {
                    dst[i] = dst[i] + c[0] * a0[i] + c[1] * a1[i] + c[2] * a2[i] + c[3] * a3[i];
                }
                t += 4;
            }
            while t <= j {
                let c = f.l[(j, t)];
                let a = &f.l.col_as_slice(t)[j..][..n];
                for i in 0..n {
                    dst[i] += c * a[i];
                }
                t += 1;
            }
            shift(j, dst);
        }
        let threads = crate::pieces::degree();
        let done =
            cholesky_in_place(out.as_mut(), threads, (LEAF, TILE), Some(&mut self.chol)).is_ok();
        let mut made = SpdFactor {
            l: out,
            log_det: OnceLock::new(),
            attempts: 0,
            jitter: 0.0,
            moves: 0,
        };
        let ok = done && {
            clear_upper(&mut made.l);
            made.is_a_factor()
        };
        if ok {
            std::mem::swap(&mut f.l, &mut made.l);
            f.log_det = OnceLock::new();
        }
        self.spares.push(made);
        ok
    }

    /// A copy of `f`, written over a kept factor of its order where there
    /// is one: `f.clone()`, to the bit.
    pub(crate) fn copy(&mut self, f: &SpdFactor) -> SpdFactor {
        match self.spare(f.order()) {
            Some(mut spare) => {
                spare.clone_from(f);
                spare
            }
            None => f.clone(),
        }
    }

    /// A kept factor of order `k`, taken out of the working space.
    fn spare(&mut self, k: usize) -> Option<SpdFactor> {
        self.spares
            .iter()
            .position(|f| f.order() == k)
            .map(|i| self.spares.swap_remove(i))
    }

    /// Keep `f`, a factor its holder has done with, for a later
    /// [`Self::factor`] to write over.
    pub(crate) fn give(&mut self, f: SpdFactor) {
        self.spares.push(f);
    }

    /// Drop the kept factors, keeping faer's scratch: what a holder at rest
    /// does, whose factors are as large as the ones it held, while the
    /// scratch is small and its next factorization would make it again.
    pub(crate) fn drop_spares(&mut self) {
        self.spares = Vec::new();
    }

    /// How many factors are kept to be written over.
    #[cfg(test)]
    pub(crate) fn kept(&self) -> usize {
        self.spares.len()
    }
}

impl Clone for FactorWork {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for FactorWork {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for FactorWork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FactorWork")
    }
}

/// Above this order faer's Cholesky blocks; at or below it, one call.
const RECURSION_THRESHOLD: usize = 64;

/// faer's block for its right-looking Cholesky.
const BLOCK: usize = 128;

/// `A = L Lᵀ` in place, the lower triangle read and written: faer's
/// `cholesky_in_place` step for step, with each step's two parallel calls
/// cut into pieces fixed by the order alone. faer factorizes a matrix past
/// [`RECURSION_THRESHOLD`] by blocks of `min(n.next_power_of_two() / 2,
/// BLOCK)` columns, right-looking: the diagonal block by its own recursion,
/// the panel below it by a triangular solve, and the trailing matrix by a
/// symmetric product. Here the diagonal block is faer's own sequential
/// call, the panel is solved in bands of rows ([`col_parts`]), and the
/// product is [`syrk_lower_cut`]'s pieces: on aarch64 the calls faer makes,
/// so the factor is faer's to the bit, at every pool size. `Err` on a
/// pivot that is not positive, as faer's.
fn cholesky_in_place(
    mut a: MatMut<'_, f64>,
    threads: usize,
    cut: (usize, usize),
    mut work: Option<&mut CholWork>,
) -> Result<(), llt::factor::LltError> {
    let n = a.nrows();
    if n <= RECURSION_THRESHOLD {
        return cholesky_seq(a, work);
    }
    let bs = (n.next_power_of_two() / 2).min(BLOCK);
    let mut j = 0;
    while j < n {
        let b = bs.min(n - j);
        let (mut a00, _, mut a10, a11) = a.rb_mut().get_mut(j.., j..).split_at_mut(b, b);
        cholesky_seq(a00.rb_mut(), work.as_deref_mut()).map_err(|e| match e {
            llt::factor::LltError::NonPositivePivot { index } => {
                llt::factor::LltError::NonPositivePivot { index: j + index }
            }
        })?;
        let a00 = a00.rb();
        spread(
            col_parts(a10.rb_mut().transpose_mut(), cut.1),
            threads,
            |band| {
                faer::linalg::triangular_solve::solve_lower_triangular_in_place(
                    a00,
                    band,
                    Par::Seq,
                );
            },
        );
        syrk_lower_cut(a11, a10.rb().transpose(), -1.0, threads, cut);
        j += b;
    }
    Ok(())
}

/// The largest order [`small_llt`] is written for. Orders up to
/// [`small_limit`] (this, or less) are factorized by it, the rest by faer;
/// the bits are faer's either way.
const SMALL: usize = 12;

/// The order up to which [`small_llt`] is taken where its loop runs fused on
/// an x86-64 CPU with AVX2 and FMA. There faer's own kernel is vectorized
/// and wins from order 11 up (factor alone, own loop over faer's, x86-64-v3
/// build: order 8 takes 0.89 of faer's time, 9 and 10 0.99 to 1.00, 11 1.11,
/// 12 1.14, 13 1.05), so the loop stops at 8, which leaves the margin.
const SMALL_AVX2: usize = 8;

/// The switch order for a machine: [`SMALL_AVX2`] where the loop is the
/// fused AVX2 one on x86-64, else [`SMALL`] (the loop wins to 12 on arm64
/// and in an x86-64 build without AVX2: 0.63 to 0.975 of faer's time at
/// every order 1 to 12 there).
fn small_limit_for(fused_x86: bool) -> usize {
    if fused_x86 { SMALL_AVX2 } else { SMALL }
}

/// [`small_limit_for`] for the machine this runs on.
fn small_limit() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        small_limit_for(crate::sgd::x86_v3().is_some())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        small_limit_for(false)
    }
}

// How many times this thread has taken `small_llt` and `small_solve`: the
// two paths give faer's bits, so the order that sends a call to one or the
// other (the thresholds' two sides) is read from here.
#[cfg(test)]
thread_local! {
    static SMALL_TAKEN: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// The lower factor of an order-`N` matrix in `b`, held by column (`b[j][i]`
/// is entry `(i, j)`), the lower triangle read and written: faer's own
/// sequential Cholesky for one batch of rows (`simd_cholesky`), written as
/// the loop each of its lanes runs, so that the bits are faer's. Entry
/// `(i, j)` starts at its own value, takes `-l_jk * l_ik + ·` for
/// `k = 0, 1, ...` in turn, and, once the pivot `l_jj² = ·` is known to be
/// positive, is multiplied by `1 / sqrt(·)` -- the pivot's own entry too, so
/// that `l_jj` is the pivot times the reciprocal of its root, not the root.
/// Each lane of faer's vector holds one such entry, so the width of the
/// vectors and the number of row batches change no bit. What does is
/// whether that sum is fused, which is faer's instruction set's choice
/// (`mul_add_e_f64s` in pulp): fused in AVX2 and in NEON, two roundings in
/// pulp's scalar fallback; `FUSED` says which. `Err(j)` at the first pivot
/// that is not positive, or whose root is zero or not finite, as faer's
/// `NonPositivePivot { index: j }`. The order is a constant so that the
/// loops are unrolled and index nothing out of range.
#[inline(always)]
fn llt_loop<const N: usize, const FUSED: bool>(b: &mut [[f64; N]; N]) -> Result<(), usize> {
    for j in 0..N {
        for i in j..N {
            let mut s = b[j][i];
            for col in &b[..j] {
                s = if FUSED {
                    (-col[j]).mul_add(col[i], s)
                } else {
                    (-col[j]) * col[i] + s
                };
            }
            b[j][i] = s;
        }
        let pivot = b[j][j];
        // faer's `!(pivot > 0)`: NaN is refused here, at its own pivot.
        if pivot.partial_cmp(&0.0) != Some(Ordering::Greater) {
            return Err(j);
        }
        let root = pivot.sqrt();
        if root == 0.0 || !root.is_finite() {
            return Err(j);
        }
        let inv = root.recip();
        for v in &mut b[j][j..] {
            *v *= inv;
        }
    }
    Ok(())
}

/// [`llt_loop`] with the fusing faer's choice of instruction set has on this
/// CPU, and in a vector unit's feature context where that is AVX2 and FMA,
/// which is where `mul_add` is one instruction (pulp's check, made once, and
/// its safe calls: no `unsafe` here). Pulp's own `Arch` picks, in this order,
/// AVX2 where the CPU has it (fused), else its scalar fallback (two
/// roundings, so the loop must not fuse: a software `fma` would also be slow)
/// on x86-64; NEON (fused) on aarch64, where every target has it; the scalar
/// fallback elsewhere. Not inlined, so that one copy of the loop stands
/// whatever the build's target features are.
#[inline(never)]
fn llt_dispatched<const N: usize>(b: &mut [[f64; N]; N]) -> Result<(), usize> {
    #[cfg(target_arch = "x86_64")]
    {
        struct Lanes<'a, const N: usize>(&'a mut [[f64; N]; N]);
        impl<const N: usize> pulp::WithSimd for Lanes<'_, N> {
            type Output = Result<(), usize>;
            #[inline(always)]
            fn with_simd<S: pulp::Simd>(self, _: S) -> Self::Output {
                llt_loop::<N, true>(self.0)
            }
        }
        match crate::sgd::x86_v3() {
            Some(simd) => pulp::Simd::vectorize(simd, Lanes(b)),
            None => llt_loop::<N, false>(b),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        llt_loop::<N, true>(b)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        llt_loop::<N, false>(b)
    }
}

/// `a` of order `N` through [`llt_dispatched`]: the lower triangle
/// is copied out and back. The strict upper triangle is left as it was.
fn llt_of<const N: usize>(a: &mut MatMut<'_, f64>) -> Result<(), llt::factor::LltError> {
    let mut b = [[0.0f64; N]; N];
    for j in 0..N {
        for i in j..N {
            b[j][i] = a[(i, j)];
        }
    }
    let out = llt_dispatched(&mut b);
    for j in 0..N {
        for i in j..N {
            a[(i, j)] = b[j][i];
        }
    }
    out.map_err(|index| llt::factor::LltError::NonPositivePivot { index })
}

/// faer's sequential Cholesky of `a` of an order up to [`SMALL`], to the
/// bit, without faer's scratch and its dispatch, which at these orders are
/// most of the call. Where faer writes the strict upper triangle with the
/// lanes of a batch that no reader takes, this leaves it as it was.
fn small_llt(mut a: MatMut<'_, f64>) -> Result<(), llt::factor::LltError> {
    #[cfg(test)]
    SMALL_TAKEN.with(|t| t.set((t.get().0 + 1, t.get().1)));
    macro_rules! by_order {
        ($($n:literal)*) => {
            match a.nrows() {
                0 => Ok(()),
                $($n => llt_of::<$n>(&mut a),)*
                n => unreachable!("small_llt of order {n}, past {SMALL}"),
            }
        };
    }
    by_order!(1 2 3 4 5 6 7 8 9 10 11 12)
}

/// The largest order [`llt_cols`] takes: faer's own sequential Cholesky
/// factorizes up to here in one unblocked pass ([`RECURSION_THRESHOLD`]),
/// so its bits are the loop's.
const COLS: usize = RECURSION_THRESHOLD;

// How many times this thread has taken `llt_cols`: the order that sends a
// call to it is read from here, as `SMALL_TAKEN`'s.
#[cfg(test)]
thread_local! {
    static COLS_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// [`llt_loop`]'s arithmetic in place on `a`'s lower triangle, of any order
/// (taken from [`SMALL`] + 1 to [`COLS`]), a column at a time: column `j`
/// takes `-l_jc · l_ic + ·` from each earlier column `c` in turn, a batch of
/// eight rows held in registers across every `c`, which a vector unit takes
/// a few rows at a time, then is multiplied by the reciprocal of its pivot's
/// root. Each entry `(i, j)` takes the same products in the same order as
/// [`llt_loop`]'s, `c = 0, 1, ...`, fused as `FUSED` says, so the bits are
/// its and faer's; only the order the entries are visited in differs, which
/// is faer's own (its lanes are rows of a batch). `Err(j)` at the first
/// pivot that is not positive, or whose root is zero or not finite, as
/// faer's. faer's call reaches the same arithmetic through its dispatch and
/// scratch, and an order past [`SMALL`] went to it: on arm64 (Apple M4 Pro)
/// this takes 0.66 of its time at 13, 0.73 at 16, 0.71 at 20, 0.86 at 24
/// and 0.89 at 32 (task 479, `examples/factor_crossover.rs`).
#[inline(always)]
fn llt_cols<const FUSED: bool>(
    mut a: MatMut<'_, f64, usize, usize, faer::ContiguousFwd>,
) -> Result<(), usize> {
    const B: usize = 8;
    let n = a.nrows();
    for j in 0..n {
        let (left, right) = a.rb_mut().split_at_col_mut(j);
        let left = left.rb();
        let cj = &mut right.col_mut(0).as_slice_mut()[j..];
        let len = cj.len();
        let mut r = 0;
        while r + B <= len {
            let mut acc: [f64; B] = cj[r..r + B].try_into().expect("a batch");
            for c in 0..j {
                let col = left.col(c).as_slice();
                let m = -col[j];
                let xs: &[f64; B] = col[j + r..j + r + B].try_into().expect("a batch");
                for (v, &x) in acc.iter_mut().zip(xs) {
                    *v = if FUSED { m.mul_add(x, *v) } else { m * x + *v };
                }
            }
            cj[r..r + B].copy_from_slice(&acc);
            r += B;
        }
        for (i, v) in cj[r..].iter_mut().enumerate() {
            let mut acc = *v;
            for c in 0..j {
                let col = left.col(c).as_slice();
                let (m, x) = (-col[j], col[j + r + i]);
                acc = if FUSED {
                    m.mul_add(x, acc)
                } else {
                    m * x + acc
                };
            }
            *v = acc;
        }
        let pivot = cj[0];
        // faer's `!(pivot > 0)`: NaN is refused here, at its own pivot.
        if pivot.partial_cmp(&0.0) != Some(Ordering::Greater) {
            return Err(j);
        }
        let root = pivot.sqrt();
        if root == 0.0 || !root.is_finite() {
            return Err(j);
        }
        let inv = root.recip();
        for v in cj.iter_mut() {
            *v *= inv;
        }
    }
    Ok(())
}

/// The most vectors [`llt_lanes`] holds in registers across the earlier
/// columns: enough independent sums to keep every fused multiply-add unit
/// busy through its latency (two units of four cycles on an x86-64 core,
/// eight sums of four lanes; four units on an Apple core, sixteen of two),
/// and few enough to stay in the sixteen (AVX2) or thirty-two (NEON) vector
/// registers with the broadcast and the loads.
const fn lanes_group(lanes: usize) -> usize {
    if lanes >= 4 { 8 } else { 16 }
}

/// [`llt_cols`] in a vector unit's lanes, fused, every entry's products in
/// the same order (`c = 0, 1, ...`), so the bits are its and faer's: column
/// `j`'s rows below the diagonal are taken as vectors of `S::F64_LANES`
/// rows, the last one moved up to end at the column's end where the count
/// does not divide (its rows already in the vector above it are computed
/// twice, from the same values, to the same bits, and that pair is always
/// held in the same pass, so neither reads the other's result), up to
/// [`lanes_group`] vectors held across every earlier column at once; a
/// column shorter than a vector is taken a row at a time. Where
/// [`llt_cols`] held eight rows in one register's worth of sums, a long
/// column's sums were one dependent chain a lane, and each row past the
/// last full batch a chain of its own, run one after another: on x86-64
/// that loop was bound by the latency of its multiply-adds (task 479, the
/// x86 regression).
#[inline(always)]
fn llt_lanes<S: pulp::Simd>(
    simd: S,
    mut a: MatMut<'_, f64, usize, usize, faer::ContiguousFwd>,
) -> Result<(), usize> {
    let lanes = S::F64_LANES;
    let group = lanes_group(lanes);
    let n = a.nrows();
    for j in 0..n {
        let (left, right) = a.rb_mut().split_at_col_mut(j);
        let left = left.rb();
        let cj = &mut right.col_mut(0).as_slice_mut()[j..];
        let len = cj.len();
        if len < lanes {
            #[cfg(test)]
            SHORT_COLUMNS.with(|t| t.set(t.get() + 1));
            for (i, v) in cj.iter_mut().enumerate() {
                let mut acc = *v;
                for c in 0..j {
                    let col = left.col(c).as_slice();
                    acc = (-col[j]).mul_add(col[j + i], acc);
                }
                *v = acc;
            }
        } else {
            let full = len / lanes;
            let tail = len % lanes != 0;
            // The last pass holds the moved-up vector with the one it
            // overlaps; the rest of the full vectors, `group` at a time.
            let last = full.min(if tail { group - 1 } else { group });
            lanes_pass(simd, left, cj, j, full - last, last, tail);
            let mut hi = full - last;
            while hi > 0 {
                let count = hi.min(group);
                lanes_pass(simd, left, cj, j, hi - count, count, false);
                hi -= count;
            }
        }
        let pivot = cj[0];
        // faer's `!(pivot > 0)`: NaN is refused here, at its own pivot.
        if pivot.partial_cmp(&0.0) != Some(Ordering::Greater) {
            return Err(j);
        }
        let root = pivot.sqrt();
        if root == 0.0 || !root.is_finite() {
            return Err(j);
        }
        let inv = root.recip();
        let (head, rest) = S::as_mut_simd_f64s(cj);
        let by = simd.splat_f64s(inv);
        for v in head {
            *v = simd.mul_f64s(*v, by);
        }
        for v in rest {
            *v *= inv;
        }
    }
    Ok(())
}

/// One pass of [`llt_lanes`] over column `j` (`cj`, from the diagonal
/// down): `count` full vectors from vector `first`, and the moved-up last
/// vector if `tail`, each sum in a register of its own ([`lanes_block`]).
#[inline(always)]
fn lanes_pass<S: pulp::Simd>(
    simd: S,
    left: MatRef<'_, f64, usize, usize, faer::ContiguousFwd>,
    cj: &mut [f64],
    j: usize,
    first: usize,
    count: usize,
    tail: bool,
) {
    #[cfg(test)]
    VECTORS.with(|t| t.set(t.get() + count + usize::from(tail)));
    macro_rules! by_count {
        ($($n:literal)*) => {
            match (count, tail) {
                $(
                    ($n, false) => lanes_block::<S, $n, false>(simd, left, cj, j, first),
                    ($n, true) => lanes_block::<S, $n, true>(simd, left, cj, j, first),
                )*
                _ => unreachable!("a pass of {count} vectors"),
            }
        };
    }
    by_count!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16)
}

/// `N` full vectors of column `j` from vector `first` (and the moved-up
/// last one if `TAIL`), loaded, taking `-l_jc · l_ic + ·` from each earlier
/// column `c` in turn, then stored.
#[inline(always)]
fn lanes_block<S: pulp::Simd, const N: usize, const TAIL: bool>(
    simd: S,
    left: MatRef<'_, f64, usize, usize, faer::ContiguousFwd>,
    cj: &mut [f64],
    j: usize,
    first: usize,
) {
    let lanes = S::F64_LANES;
    let load = |v: &[f64]| S::as_simd_f64s(v).0[0];
    let (r0, t) = (first * lanes, cj.len() - lanes);
    let mut acc = [simd.splat_f64s(0.0); N];
    for (s, v) in acc
        .iter_mut()
        .zip(cj[r0..r0 + N * lanes].chunks_exact(lanes))
    {
        *s = load(v);
    }
    let mut at = if TAIL {
        load(&cj[t..t + lanes])
    } else {
        simd.splat_f64s(0.0)
    };
    for c in 0..j {
        let col = &left.col(c).as_slice()[j..];
        let m = simd.splat_f64s(-col[0]);
        for (s, x) in acc
            .iter_mut()
            .zip(col[r0..r0 + N * lanes].chunks_exact(lanes))
        {
            *s = simd.mul_add_e_f64s(m, load(x), *s);
        }
        if TAIL {
            at = simd.mul_add_e_f64s(m, load(&col[t..t + lanes]), at);
        }
    }
    for (s, v) in acc
        .iter()
        .zip(cj[r0..r0 + N * lanes].chunks_exact_mut(lanes))
    {
        S::as_mut_simd_f64s(v).0[0] = *s;
    }
    if TAIL {
        S::as_mut_simd_f64s(&mut cj[t..t + lanes]).0[0] = at;
    }
}

/// The smallest order [`llt_lanes`] takes where the vector unit is NEON
/// (arm64); [`llt_cols`] below it. An Apple core runs `llt_cols`'s
/// leftover rows, each a chain of its own, side by side out of order, so
/// up to 15 its batch of eight and the rows past it are as fast as the
/// lanes, whose passes cost more to set up a column: on an Apple M4 Pro,
/// the factorization alone at 13 took 1.05 to 1.08 of `llt_cols`' time in
/// lanes, level at 16, 0.91 at 20 and 0.81 at 32 (`factor_crossover`); in
/// `hmm` (two states, full) 1.02 at 13, level at 16, 0.96 at 20 and 0.86
/// at 32 (task 479, the x86 regression). On x86-64 with AVX2 the lanes
/// take every order from 13: `llt_cols` compiled there to scalar sums, a
/// chain a lane, and a core with a smaller window ran its leftover rows'
/// chains largely one after another.
#[cfg(target_arch = "aarch64")]
const NEON_LANES_FROM: usize = 16;

// How many times this thread has taken `llt_lanes`, and how many columns it
// took a row at a time.
#[cfg(test)]
thread_local! {
    static LANES_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SHORT_COLUMNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static VECTORS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// [`llt_cols`] with the fusing faer's instruction set has on this CPU, in a
/// vector unit's feature context where that is AVX2 and FMA, as
/// [`llt_dispatched`] picks it; in that unit's lanes ([`llt_lanes`]) where
/// it is AVX2, or NEON from [`NEON_LANES_FROM`].
#[inline(never)]
fn cols_dispatched(
    a: MatMut<'_, f64, usize, usize, faer::ContiguousFwd>,
) -> Result<(), llt::factor::LltError> {
    #[cfg(test)]
    COLS_TAKEN.with(|t| t.set(t.get() + 1));
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    struct Lanes<'a>(MatMut<'a, f64, usize, usize, faer::ContiguousFwd>);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    impl pulp::WithSimd for Lanes<'_> {
        type Output = Result<(), usize>;
        #[inline(always)]
        fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
            #[cfg(test)]
            LANES_TAKEN.with(|t| t.set(t.get() + 1));
            llt_lanes(simd, self.0)
        }
    }
    #[cfg(target_arch = "x86_64")]
    let out = match crate::sgd::x86_v3() {
        Some(simd) => pulp::Simd::vectorize(simd, Lanes(a)),
        None => llt_cols::<false>(a),
    };
    #[cfg(target_arch = "aarch64")]
    let out = match pulp::aarch64::Neon::try_new() {
        Some(simd) if a.nrows() >= NEON_LANES_FROM => pulp::Simd::vectorize(simd, Lanes(a)),
        _ => llt_cols::<true>(a),
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let out = llt_cols::<false>(a);
    out.map_err(|index| llt::factor::LltError::NonPositivePivot { index })
}

/// [`cols_dispatched`], called from [`cholesky_seq`] through a function
/// marked cold, so that the compiler lays the call out at the end of
/// `cholesky_seq`. Called directly, the call sat between the order's test
/// and the small factor's jump table, which the compiler moved up behind
/// it, faer's path moved to the end, and the small factor's last store was
/// copied into each order's branch; on x86-64 (AMD EPYC 9V74) `ew_class`
/// (tied) at 4, 8 and 12 features ran 1.01 to 1.05 of its time before the
/// loop, in both function layouts (task 479). Through this, in the x86-64
/// release build (thin LTO), `cholesky_seq` is its code before the loop with
/// the test of the order (8 instructions, 32 bytes) on faer's path and this
/// call at its end: every later block is where it was, 32 bytes on. The
/// cost at 13 and over is one more call, a jump to `cols_dispatched`.
#[cold]
#[inline(never)]
fn cols_cold(
    a: MatMut<'_, f64, usize, usize, faer::ContiguousFwd>,
) -> Result<(), llt::factor::LltError> {
    cols_dispatched(a)
}

/// Largest order where [`cholesky_multinomial`] prefers [`cols_dispatched`]
/// (`llt_lanes` NEON/AVX2, zero heap allocations and faster than `faer`'s
/// blocked path up through `n = 80`) before handing larger orders (`n > 80`,
/// where BLAS-3 GEMM blocking wins ~1.8×) to `faer::cholesky_in_place`.
const ZERO_ALLOC_CHOL_MAX: usize = 80;

/// Sequential SIMD Cholesky of `a` (lower triangle in place) for `multinomial`:
/// [`small_llt`] up to [`small_limit`], [`cols_dispatched`] (`llt_lanes`, zero
/// allocations) up to [`ZERO_ALLOC_CHOL_MAX`], and `faer`'s blocked
/// `cholesky_in_place` with reusable [`CholWork`] above it.
pub(crate) fn cholesky_multinomial(
    mut a: MatMut<'_, f64>,
    work: Option<&mut CholWork>,
) -> Result<(), llt::factor::LltError> {
    let n = a.nrows();
    if n <= small_limit() {
        return small_llt(a);
    }
    if n <= ZERO_ALLOC_CHOL_MAX
        && let Some(cols) = a.rb_mut().try_as_col_major_mut()
    {
        return cols_dispatched(cols);
    }
    let req = llt::factor::cholesky_in_place_scratch::<f64>(n, Par::Seq, Default::default());
    let mut own;
    let stack = match work {
        Some(w) => w.stack(req),
        None => {
            own = MemBuffer::new(req);
            MemStack::new(&mut own)
        }
    };
    llt::factor::cholesky_in_place(a, Default::default(), Par::Seq, stack, Default::default())
        .map(|_| ())
}

/// Scratch bytes [`cholesky_multinomial`] keeps in [`CholWork`] at order `n`.
pub(crate) fn cholesky_multinomial_scratch_bytes(n: usize) -> usize {
    if n <= ZERO_ALLOC_CHOL_MAX {
        0
    } else {
        llt::factor::cholesky_in_place_scratch::<f64>(n, Par::Seq, Default::default()).size_bytes()
    }
}

/// faer's own Cholesky of `a`, sequential, its scratch in `work` where the
/// caller keeps one, else in a buffer of its own; to the bit, an order up to
/// the machine's small limit by [`small_llt`] and one past [`SMALL`] up to
/// [`COLS`] by [`llt_cols`] where `a`'s columns are contiguous (an x86-64
/// CPU with AVX2 takes faer's call from 9 to 12, where it was the faster),
/// through [`cols_cold`].
fn cholesky_seq(
    mut a: MatMut<'_, f64>,
    work: Option<&mut CholWork>,
) -> Result<(), llt::factor::LltError> {
    let n = a.nrows();
    if n <= small_limit() {
        return small_llt(a);
    }
    if n > SMALL
        && n <= COLS
        && let Some(cols) = a.rb_mut().try_as_col_major_mut()
    {
        return cols_cold(cols);
    }
    let req = llt::factor::cholesky_in_place_scratch::<f64>(n, Par::Seq, Default::default());
    let mut own;
    let stack = match work {
        Some(w) => w.stack(req),
        None => {
            own = MemBuffer::new(req);
            MemStack::new(&mut own)
        }
    };
    llt::factor::cholesky_in_place(a, Default::default(), Par::Seq, stack, Default::default())
        .map(|_| ())
}

// How many times this thread has solved right-hand sides in one band: the
// bands give the same bits, so the count is what tells the sides of the
// switch apart.
#[cfg(test)]
thread_local! {
    static NARROW_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `X ← A⁻¹ X` from the lower factor `L` of `A`: the two triangular solves
/// `faer`'s `Llt::solve_in_place` makes, sequential, on bands of the
/// right-hand sides fixed by their count ([`col_parts`]), the bands on the
/// pool's threads. One band below 256 right-hand sides, solved where it is:
/// the call [`spread`] makes on a list of one band, without the list, which
/// was an allocation on every solve -- one a row of each quadratic form
/// `ew_class` and a quantile nudge read.
fn solve_in_place(l: &Mat<f64>, rhs: MatMut<'_, f64>) {
    let l = l.as_ref();
    if rhs.ncols() < 2 * TILE {
        #[cfg(test)]
        NARROW_TAKEN.with(|t| t.set(t.get() + 1));
        return solve_band(l, rhs);
    }
    spread(col_parts(rhs, TILE), crate::pieces::degree(), |band| {
        solve_band(l, band)
    });
}

/// Orders up to this are solved by [`small_solve`], the rest by faer: faer's
/// triangular solve takes its base case, without a matrix product, up to here.
const SMALL_SOLVE: usize = 4;

/// `X ← A⁻¹ X` from the lower factor `L` of `A` of an order up to
/// [`SMALL_SOLVE`]: faer's two triangular solves where they reach their base
/// case at once, written out, so that the bits are faer's. Forward, `y_i` is
/// `x_i · (1/l_ii)`, then `+ (-l_ij · (1/l_ii)) · y_j` for `j = 0, 1, ...` in
/// turn, a product and a sum each (faer's base case fuses nothing); backward,
/// faer solves `Lᵀ` as the lower triangle of `Lᵀ` with its rows and columns
/// reversed, so the same recursion runs from the last row up with `l_ji` in
/// place of `l_ij`. Each right-hand side is its own column: faer's split of
/// many columns into halves changes no bit.
fn small_solve(l: MatRef<'_, f64>, mut x: MatMut<'_, f64>) {
    #[cfg(test)]
    SMALL_TAKEN.with(|t| t.set((t.get().0, t.get().1 + 1)));
    let n = l.nrows();
    debug_assert!(n <= SMALL_SOLVE);
    let mut inv = [0.0f64; SMALL_SOLVE];
    for (i, v) in inv.iter_mut().enumerate().take(n) {
        *v = l[(i, i)].recip();
    }
    // `fwd[i][j]`: faer's `-l_ij / l_ii` as the product it forms;
    // `bwd[p][q]`: the same of the reversed transpose, `-l_{n-1-q, n-1-p}`
    // times the reciprocal of row `n-1-p`'s pivot.
    let mut fwd = [[0.0f64; SMALL_SOLVE]; SMALL_SOLVE];
    let mut bwd = [[0.0f64; SMALL_SOLVE]; SMALL_SOLVE];
    for i in 0..n {
        for j in 0..i {
            fwd[i][j] = (-l[(i, j)]) * inv[i];
            bwd[i][j] = (-l[(n - 1 - j, n - 1 - i)]) * inv[n - 1 - i];
        }
    }
    for c in 0..x.ncols() {
        let mut y = [0.0f64; SMALL_SOLVE];
        for i in 0..n {
            let mut s = x[(i, c)] * inv[i];
            for j in 0..i {
                s += fwd[i][j] * y[j];
            }
            y[i] = s;
        }
        let mut z = [0.0f64; SMALL_SOLVE];
        for p in 0..n {
            let mut s = y[n - 1 - p] * inv[n - 1 - p];
            for q in 0..p {
                s += bwd[p][q] * z[q];
            }
            z[p] = s;
        }
        for (p, &v) in z.iter().enumerate().take(n) {
            x[(n - 1 - p, c)] = v;
        }
    }
}

/// One band of [`solve_in_place`]: faer's two triangular solves, sequential.
fn solve_band(l: MatRef<'_, f64>, band: MatMut<'_, f64>) {
    if l.nrows() <= SMALL_SOLVE {
        return small_solve(l, band);
    }
    let mut mem = MemBuffer::new(llt::solve::solve_in_place_scratch::<f64>(
        l.nrows(),
        band.ncols(),
        Par::Seq,
    ));
    llt::solve::solve_in_place_with_conj(l, Conj::No, band, Par::Seq, MemStack::new(&mut mem));
}

/// The parallel degree [`self_adjoint_eigen`] is called at, fixed. faer
/// splits its work by the degree it is handed and reads no other count, so
/// a fixed degree is the same arithmetic in a pool of any size, and eight is
/// where the pool's speed was (`examples/solve_threads_bench.rs`: at
/// `k = 1,000`, 67 ms on 8 threads and 64.8 at faer's default on 14,
/// against 145 on one).
const EIGEN_DEGREE: usize = 8;

/// The eigendecomposition of the symmetric `a` (its lower triangle read),
/// as faer's `Mat::self_adjoint_eigen(Side::Lower)` computes it, at the
/// fixed degree [`EIGEN_DEGREE`] rather than the pool's size: the
/// eigenvalues nondecreasing, and the eigenvectors as `U`'s columns. At the
/// pool's size, from `k = 512` its last bits followed the pool; a solver of
/// tridiagonalizations and rotations has no cut by shape to give it, and a
/// fixed degree is the next thing to one (docs/PLAN.md task 231). `None`
/// when it fails.
pub(crate) fn self_adjoint_eigen(a: MatRef<'_, f64>) -> Option<(Vec<f64>, Mat<f64>)> {
    use faer::linalg::evd;
    let n = a.nrows();
    let mut u = Mat::<f64>::zeros(n, n);
    let mut s = faer::diag::Diag::<f64>::zeros(n);
    let mut mem = MemBuffer::new(evd::self_adjoint_evd_scratch::<f64>(
        n,
        evd::ComputeEigenvectors::Yes,
        Par::rayon(EIGEN_DEGREE),
        Default::default(),
    ));
    evd::self_adjoint_evd(
        a,
        s.as_mut(),
        Some(u.as_mut()),
        Par::rayon(EIGEN_DEGREE),
        MemStack::new(&mut mem),
        Default::default(),
    )
    .ok()?;
    let s = (0..n).map(|i| s[i]).collect();
    Some((s, u))
}

/// The least and largest eigenvalues of a symmetric matrix, with the
/// matrix, the eigenvalues and faer's scratch kept between calls, so a call
/// at the size of the last allocates nothing: the per-row path of a model
/// that reads a condition number now and then (`hmm`'s factored prior).
/// The eigenvalues are faer's `Mat::self_adjoint_eigenvalues`, at the same
/// parallelism. It holds nothing a caller reads, so a copy is empty.
pub(crate) struct EigenvaluesWork {
    stack: CholWork,
    a: Mat<f64>,
    s: Vec<f64>,
}

impl Default for EigenvaluesWork {
    fn default() -> Self {
        Self {
            stack: CholWork::default(),
            a: Mat::new(),
            s: Vec::new(),
        }
    }
}

impl Clone for EigenvaluesWork {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl EigenvaluesWork {
    /// `(least, largest)` of the `n × n` symmetric matrix whose `(i, j)`
    /// entry, `j ≤ i`, is `at(i, j)`; `None` where faer's solver fails or
    /// `n` is 0.
    pub(crate) fn extremes(
        &mut self,
        n: usize,
        at: impl Fn(usize, usize) -> f64,
    ) -> Option<(f64, f64)> {
        use faer::linalg::evd;
        if n == 0 {
            return None;
        }
        if self.a.nrows() != n {
            self.a = Mat::zeros(n, n);
            self.s = vec![0.0; n];
        }
        for j in 0..n {
            for i in j..n {
                self.a[(i, j)] = at(i, j);
            }
        }
        let par = faer::get_global_parallelism();
        let req = evd::self_adjoint_evd_scratch::<f64>(
            n,
            evd::ComputeEigenvectors::No,
            par,
            Default::default(),
        );
        let s = faer::diag::DiagMut::from_slice_mut(&mut self.s);
        evd::self_adjoint_evd(
            self.a.as_ref(),
            s,
            None,
            par,
            self.stack.stack(req),
            Default::default(),
        )
        .ok()?;
        Some(
            self.s
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                    (a.min(v), b.max(v))
                }),
        )
    }
}

/// Solve `A x = B` for symmetric positive definite `A` (row-major `k*k`),
/// `B` column-major `k x m`. On factorization failure retries with jitter
/// `eps * trace/k` added to the diagonal (eps escalating), returning
/// `(solution, jitter_attempts)`. Returns `None` if even the largest jitter fails.
pub fn solve_spd(a: &[f64], b: &[f64], k: usize, m: usize) -> Option<(Vec<f64>, u32)> {
    debug_assert_eq!(b.len(), k * m);
    let (l, attempts, _) = factorize(a, k)?;
    let mut x = Mat::from_fn(k, m, |i, j| b[j * k + i]);
    solve_in_place(&l, x.as_mut());
    let mut out = vec![0.0; k * m];
    for j in 0..m {
        for i in 0..k {
            out[j * k + i] = x[(i, j)];
        }
    }
    Some((out, attempts))
}

/// [`solve_spd`] together with `ln det(A)` from the same Cholesky factor
/// (jitter included), avoiding a second `O(k³)` factorization when both
/// the inverse and the log-determinant are read on the same row.
pub(crate) fn solve_spd_with_log_det(
    a: &[f64],
    b: &[f64],
    k: usize,
    m: usize,
) -> Option<(Vec<f64>, f64)> {
    debug_assert_eq!(b.len(), k * m);
    let (l, _, _) = factorize(a, k)?;
    let log_det = 2.0 * (0..k).map(|i| l[(i, i)].ln()).sum::<f64>();
    let mut x = Mat::from_fn(k, m, |i, j| b[j * k + i]);
    solve_in_place(&l, x.as_mut());
    let mut out = vec![0.0; k * m];
    for j in 0..m {
        for i in 0..k {
            out[j * k + i] = x[(i, j)];
        }
    }
    Some((out, log_det))
}

/// The working space of a caller that solves a system of one shape on every
/// row ([`solve_spd_in`]): the factor's matrix, faer's scratch and the
/// right-hand sides' matrix, each kept between calls and written over, so a
/// shape it has held allocates nothing. It holds nothing a caller reads
/// between calls.
pub(crate) struct SolveWork {
    chol: CholWork,
    l: Mat<f64>,
    x: QuadWork,
    /// The triangular solves' scratch, kept between [`solve_kept`]'s calls.
    solve: CholWork,
}

impl Default for SolveWork {
    fn default() -> Self {
        Self {
            chol: CholWork::default(),
            l: Mat::new(),
            x: QuadWork::default(),
            solve: CholWork::default(),
        }
    }
}

/// [`solve_spd`], to the bit, with its factor, scratch and right-hand sides
/// in `work` and the solution (column-major `k x m`, as [`solve_spd`]'s)
/// written into `out`: the attempts, or `None` where every jitter fails.
/// The factor is [`factorize_into`]'s, which is [`factorize`]'s to the bit,
/// and the two triangular solves are the same; only the allocations differ.
pub(crate) fn solve_spd_in(
    a: &[f64],
    b: &[f64],
    k: usize,
    m: usize,
    work: &mut SolveWork,
    out: &mut Vec<f64>,
) -> Option<u32> {
    debug_assert_eq!(b.len(), k * m);
    let attempts = factorize_kept(a, k, work)?;
    solve_kept(b, k, m, work, out);
    Some(attempts)
}

/// [`solve_spd_in`]'s factorization alone, left in `work` for any number of
/// [`solve_kept`]s against it: the attempts, or `None` where every jitter
/// fails.
pub(crate) fn factorize_kept(a: &[f64], k: usize, work: &mut SolveWork) -> Option<u32> {
    let (attempts, _) = factorize_into(a, k, &mut work.l, &mut work.chol)?;
    Some(attempts)
}

/// `A x = B` against the factor [`factorize_kept`] left in `work` (`k`, the
/// order it was made for): `B` and the solution `out` column-major `k x m`,
/// as [`solve_spd_in`]'s.
pub(crate) fn solve_kept(b: &[f64], k: usize, m: usize, work: &mut SolveWork, out: &mut Vec<f64>) {
    debug_assert_eq!(b.len(), k * m);
    let x = work.x.columns(k, m);
    for j in 0..m {
        for (i, v) in x.col_as_slice_mut(j).iter_mut().enumerate() {
            *v = b[j * k + i];
        }
    }
    let l = work.l.as_ref();
    if m < 2 * TILE && l.nrows() > SMALL_SOLVE {
        // One band, solved where it is ([`solve_band`]), its scratch the
        // one kept here rather than a buffer of its own each call: the
        // scratch is written before it is read, so the bits are the same.
        let req = llt::solve::solve_in_place_scratch::<f64>(l.nrows(), m, Par::Seq);
        llt::solve::solve_in_place_with_conj(
            l,
            Conj::No,
            x.as_mut(),
            Par::Seq,
            work.solve.stack(req),
        );
    } else {
        solve_in_place(&work.l, x.as_mut());
    }
    out.clear();
    for j in 0..m {
        out.extend_from_slice(x.col_as_slice(j));
    }
}

#[cfg(test)]
thread_local! {
    /// The factors [`factorize_as_given`] has made room for, rather than
    /// written over the kept one.
    pub(crate) static FACTORS_MADE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The first rung of [`factorize_into`]'s ladder alone, `A` with no jitter,
/// into `l`: whether it factorizes. A caller that refuses a jittered system knows its
/// answer here, and a singular one is not factorized a second time.
fn factorize_as_given(a: &[f64], k: usize, l: &mut Mat<f64>, work: &mut CholWork) -> bool {
    debug_assert_eq!(a.len(), k * k);
    if l.nrows() == k && l.ncols() == k {
        for j in 0..k {
            for (i, v) in l.col_as_slice_mut(j).iter_mut().enumerate() {
                *v = rung_entry(a, k, 0.0, i, j);
            }
        }
    } else {
        #[cfg(test)]
        FACTORS_MADE.with(|n| n.set(n.get() + 1));
        *l = Mat::from_fn(k, k, move |i, j| rung_entry(a, k, 0.0, i, j));
    }
    let threads = crate::pieces::degree();
    let fits = cholesky_in_place(l.as_mut(), threads, (LEAF, TILE), Some(work)).is_ok();
    if fits {
        clear_upper(l);
    }
    fits
}

/// [`solve_spd_in`] for a caller that reads a system exactly or not at
/// all: `false`, and `out` untouched, where `A` needs a jitter to factorize
/// or where a pivot of the factor of `A` scaled to a unit diagonal, `L_ii² /
/// A_ii`, is below `floor`. A pivot is at least the scaled matrix's least
/// eigenvalue, whose greatest is at least 1, so a pivot below `floor` means
/// a condition number above `1 / floor`: two terms the data cannot tell
/// apart. A system past [`KEPT_ORDER`] is factorized in space of its own.
pub(crate) fn solve_definite_in(
    solves: &mut Solves,
    a: &[f64],
    b: &[f64],
    k: usize,
    m: usize,
    floor: f64,
    out: &mut Vec<f64>,
) -> bool {
    let mut own = None;
    let work = if k > KEPT_ORDER {
        own.insert(SolveWork::default())
    } else {
        kept_work(solves, k, m)
    };
    if !factorize_as_given(a, k, &mut work.l, &mut work.chol) {
        return false;
    }
    let definite = (0..k).all(|i| {
        let l = work.l[(i, i)];
        l * l >= floor * a[i * k + i]
    });
    if definite {
        solve_kept(b, k, m, work, out);
    }
    definite
}

/// The solves' working spaces, one for each shape `(order, columns)` a
/// reader solves (a distance's, a statistic's).
pub(crate) type Solves = Vec<(usize, usize, SolveWork)>;

/// Past this order (faer's own recursion threshold, where a factorization
/// is no longer one call) a solve allocates its own space, as
/// [`crate::solve_spd`] does, rather than keep one for the thread, and a
/// reader leaves no buffer behind.
pub(crate) const KEPT_ORDER: usize = 64;

/// [`crate::solve_spd`] of `A x = B` (`B` column-major `k × m`) into `out`,
/// to the bit, in the space kept for its shape: the attempts, `None` where
/// every jitter fails.
pub(crate) fn solve_in(
    solves: &mut Solves,
    a: &[f64],
    b: &[f64],
    k: usize,
    m: usize,
    out: &mut Vec<f64>,
) -> Option<u32> {
    if k > KEPT_ORDER {
        let (x, attempts) = crate::solve_spd(a, b, k, m)?;
        *out = x;
        return Some(attempts);
    }
    solve_spd_in(a, b, k, m, kept_work(solves, k, m), out)
}

/// The working space kept for the shape `(k, m)`, made where there is none.
pub(crate) fn kept_work(solves: &mut Solves, k: usize, m: usize) -> &mut SolveWork {
    let at = match solves.iter().position(|(sk, sm, _)| (*sk, *sm) == (k, m)) {
        Some(at) => at,
        None => {
            if solves.len() >= 16 {
                solves.clear();
            }
            solves.push((k, m, SolveWork::default()));
            solves.len() - 1
        }
    };
    &mut solves[at].2
}

/// [`solve_spd`] of `C + ridge·I` with one right-hand side `b`, `C`
/// symmetric over `k` features and given as its lower triangle packed row
/// by row ([`crate::LowerTriangle::packed`]), with no square laid out: each
/// rung's matrix is made from the packed rows as [`solve_spd`] makes it
/// from `C + ridge·I`'s square -- `c_ij` below the diagonal, `(c_ii +
/// ridge) + jitter` on it, the same trace -- so the solution and the
/// attempts are its to the bit. `ew_cov`'s `mahal` was this, a
/// factorization a row: laying the square out first, zeroed, then the
/// triangle's rows into it, cost it 4% of its speed at 20 features on arm64
/// against the one copy of a square it made when the matrix was kept as
/// one. It now factorizes in a kept working space ([`FactorWork`]) and
/// solves in a kept column ([`SpdFactor::solve_dot`]), the same arithmetic
/// with nothing allocated (task 479); this stays as the reference its tests
/// hold that path to.
#[cfg(test)]
pub(crate) fn solve_spd_ridged(
    c: &[f64],
    ridge: f64,
    b: &[f64],
    k: usize,
) -> Option<(Vec<f64>, u32)> {
    debug_assert_eq!(b.len(), k);
    debug_assert_eq!(c.len(), crate::ewcov::row_at(k));
    let diag = |i: usize| c[crate::ewcov::row_at(i) + i] + ridge;
    let trace: f64 = (0..k).map(diag).sum();
    let base = jitter_base(trace, k, diag);
    let threads = crate::pieces::degree();
    for (attempts, &eps) in JITTER.iter().enumerate() {
        let jitter = jitter_of(base, eps);
        let mut l = Mat::from_fn(k, k, |i, j| match i.cmp(&j) {
            Ordering::Less => 0.0,
            Ordering::Equal => diag(i) + jitter,
            Ordering::Greater => c[crate::ewcov::row_at(i) + j] + 0.0,
        });
        if cholesky_in_place(l.as_mut(), threads, (LEAF, TILE), None).is_ok() {
            clear_upper(&mut l);
            let mut x = Mat::from_fn(k, 1, |i, _| b[i]);
            solve_in_place(&l, x.as_mut());
            return Some(((0..k).map(|i| x[(i, 0)]).collect(), attempts as u32));
        }
    }
    None
}

/// A Cholesky factorization of a symmetric positive definite `A` kept for
/// reuse: the factor of the matrix actually factorized (with the diagonal
/// jitter it needed, escalating as in [`solve_spd`]), its `ln det`, and the
/// number of jitter attempts. A caller whose matrix does not change between
/// rows -- `ew_class`'s classes that did not learn the row -- keeps this and
/// pays the O(k³) factorization once instead of on every row; the solves it
/// serves are the ones [`quad_forms_logdet`] does, so the numbers are the
/// same to the bit. A caller whose matrix moves by
/// a scale and a rank-one step, or by a rescaling of its rows and columns,
/// can move the factor with it in `O(k²)` ([`Self::updated`],
/// [`Self::congruent`]); a factor so moved holds the moved matrix to
/// rounding, not to the bit of a fresh factorization of it. So a factor an
/// owner moves is part of its state: written as its order, `L`'s packed
/// lower triangle, its jitter rung and its moves, and read back as the same
/// factor, never factorized again (`SpdFactorState`), so a model restored
/// from it reads the factor the saved model held.
#[derive(Debug, Serialize, Deserialize)]
#[serde(into = "SpdFactorState", try_from = "SpdFactorState")]
pub struct SpdFactor {
    /// `L`, lower triangular with a positive diagonal and zeros above it:
    /// `L Lᵀ` is the matrix factorized, jitter included.
    l: Mat<f64>,
    /// `ln det`, taken on the first read: `ewridge`'s solves never read it,
    /// and at one solve a row its `k` logarithms were 1% of the row.
    log_det: OnceLock<f64>,
    attempts: u32,
    jitter: f64,
    /// In-place moves since the factorization ([`SpdFactor::MAX_MOVES`]).
    moves: u32,
}

impl SpdFactor {
    /// In-place moves a factor takes ([`Self::updated`], [`Self::congruent`])
    /// before it refuses the next, and its owner factorizes afresh: how the
    /// rounding the moves leave is bounded (task 170). Each move is backward
    /// stable -- the factor it leaves is that of the moved matrix to a few
    /// units of rounding in that matrix's size -- and the errors add, so a
    /// factor moved `n` times carries `n` of them where a fresh one carries
    /// one. Under a mean form each update's scale `c < 1` also shrinks the
    /// older ones, but without decay `c` tends to 1 and they stay. A count
    /// bounds that drift without reading the matrix, which a check would do
    /// at `O(k²)` a move, the cost of the move itself, and it is a function
    /// of the moves alone, so where the refactorizations fall does not depend
    /// on how a stream is chunked. Measured over positive definite matrices
    /// conditioned up to `1e12` (`a_factor_moved_to_its_cap_still_holds_
    /// its_matrix_and_moves_no_more`), the error grows about as the square
    /// root of the moves: after 64 to 127 of them `L Lᵀ` was off its matrix
    /// by at most 17 units of rounding in the matrix's size, after 256 to 511
    /// by at most 35, where a fresh factorization was off by at most 2. At
    /// this cap, within an order of magnitude of a fresh factorization, the
    /// refactorization it forces costs `O(k³)/64` a move, a fraction of the
    /// move.
    pub const MAX_MOVES: u32 = 64;

    /// Mark a factor of a raised system ([`FactorWork::factor_judged`]) as one:
    /// after `refused` systems, at rung `eps` of [`RAISE`], which stands where
    /// a jitter does. It is no longer the factor of a mean-form Gram's system,
    /// so no row moves it ([`Self::can_move`]).
    pub(crate) fn mark_raised(&mut self, refused: u32, eps: f64) {
        self.attempts = refused;
        self.jitter = eps;
    }

    /// Factorize `A` (row-major `k*k`), or `None` if every jitter fails.
    pub fn of(a: &[f64], k: usize) -> Option<Self> {
        let (l, attempts, jitter) = factorize(a, k)?;
        Some(Self {
            l,
            log_det: OnceLock::new(),
            attempts,
            jitter,
            moves: 0,
        })
    }

    /// [`Self::of`], to the bit, written into `spare`'s matrix where there
    /// is one -- a factor its owner has done with, whose entries, jitter and
    /// moves are all overwritten -- and with faer's scratch in `work`: a
    /// caller that factorizes on a schedule keeps both and allocates nothing
    /// for a factor of an order it has held before. `None` if every jitter
    /// fails, and the spare is spent.
    pub(crate) fn of_in(
        a: &[f64],
        k: usize,
        spare: Option<Self>,
        work: &mut CholWork,
    ) -> Option<Self> {
        let mut l = spare.map_or_else(Mat::new, |f| f.l);
        let (attempts, jitter) = factorize_into(a, k, &mut l, work)?;
        Some(Self {
            l,
            log_det: OnceLock::new(),
            attempts,
            jitter,
            moves: 0,
        })
    }

    /// [`Self::of_in`] of `C + ridge·I` from `C`'s lower triangle packed
    /// row by row, to the bit of [`Self::of_in`] on the ridged square
    /// ([`crate::LowerTriangle::ridged_lower_into`]): the square is not laid
    /// out ([`factorize_ridged_into`]).
    pub(crate) fn of_ridged_in(
        c: &[f64],
        ridge: f64,
        k: usize,
        spare: Option<Self>,
        work: &mut CholWork,
    ) -> Option<Self> {
        let mut l = spare.map_or_else(Mat::new, |f| f.l);
        let (attempts, jitter) = factorize_ridged_into(c, ridge, k, &mut l, work)?;
        Some(Self {
            l,
            log_det: OnceLock::new(),
            attempts,
            jitter,
            moves: 0,
        })
    }

    /// `ln det` of the matrix factorized (jitter included).
    pub fn log_det(&self) -> f64 {
        *self.log_det.get_or_init(|| {
            let l = &self.l;
            2.0 * (0..l.nrows()).map(|i| l[(i, i)].ln()).sum::<f64>()
        })
    }

    /// Jitter attempts the factorization needed; 0 when `A` factorized as given.
    pub fn attempts(&self) -> u32 {
        self.attempts
    }

    /// The diagonal shift the factorization needed, in `A`'s units: 0 when
    /// `A` factorized as given. A caller reading a penalty off the diagonal
    /// -- the ridge behind a coefficient's data share -- adds this to it,
    /// since it is what the factor actually carries.
    pub fn jitter(&self) -> f64 {
        self.jitter
    }

    /// In-place moves since the factorization: 0 for a factor fresh from
    /// [`Self::of`], whose numbers are a one-shot factorization's to the bit.
    pub fn moves(&self) -> u32 {
        self.moves
    }

    /// Whether [`Self::updated`] and [`Self::congruent`] would take a step:
    /// the factorization needed no jitter and the factor has room under
    /// [`Self::MAX_MOVES`]. A caller with work to do to form a move's arguments
    /// asks this first.
    pub fn can_move(&self) -> bool {
        self.attempts == 0 && self.moves < Self::MAX_MOVES
    }

    /// The factor of `A' = c·A + v vᵀ`, made from this one in `O(k²)` rather
    /// than by factorizing `A'` in `O(k³)`. `√c·L` factors `c·A`, and `v vᵀ`
    /// is added by plane rotations, column by column (LINPACK's `dchud`):
    /// with `d` the pivot and `p` the step's entry there, `r = √(d² + p²)`
    /// replaces the pivot, and each later entry of the column and of the step
    /// is rotated by `cos = d/r`, `sin = p/r`. `[√c·Lᵀ; vᵀ]` is rotated to
    /// `[L'ᵀ; 0]`, so `L' L'ᵀ = c·A + v vᵀ`, and both factors are at most 1,
    /// so a step far larger than a pivot costs no accuracy: the update is
    /// backward stable. `faer`'s `rank_r_update_clobber` forms the same
    /// column as a difference of two terms of size `r/d`, and lost three
    /// digits where the step dominated a pivot (a 2x2 at condition `1e6`:
    /// `L Lᵀ` off the matrix by 1415 units of rounding, where a fresh
    /// factorization was off by 1.9; task 170). `r` is taken over the
    /// larger of `d` and `p`, so neither overflows nor underflows in the
    /// square. `v` is the update's working space and is left holding nothing
    /// of use.
    ///
    /// Allowed only where the step is the factor's own matrix moving exactly:
    /// `c` finite and `> 0`, `v` of the factor's size and finite, and the
    /// factor one that needed no jitter. A jittered factor holds `A + δI`,
    /// and `c·(A + δI) + v vᵀ` is not the factor of `A'` nor of `A'` with the
    /// jitter a fresh factorization of it would choose (likely none), so its
    /// owner factorizes `A'` afresh. So it does after [`Self::MAX_MOVES`] moves,
    /// which bound the rounding the moves accumulate. `None` refuses the step,
    /// or reports a factor the step left with a pivot or an entry that is not
    /// a positive finite number: either way the factor is spent, and its
    /// owner factorizes `A'`.
    pub fn updated(mut self, c: f64, v: &mut [f64]) -> Option<Self> {
        let k = self.l.nrows();
        if !(self.can_move() && c > 0.0 && c.is_finite())
            || v.len() != k
            || !v.iter().all(|x| x.is_finite())
        {
            return None;
        }
        let root = c.sqrt();
        for j in 0..k {
            let col = &mut self.l.col_mut(j).try_as_col_major_mut()?.as_slice_mut()[j..];
            let (d, p) = (root * col[0], v[j]);
            // Over the larger of the two, so that neither square overflows
            // nor underflows. A pivot and a step both 0 -- the pivot
            // underflowed under `√c` -- give `0/0`, a pivot that is not a
            // number, which spends the factor (`Self::moved`).
            let big = d.abs().max(p.abs());
            let (dd, pp) = (d / big, p / big);
            let r = big * (dd * dd + pp * pp).sqrt();
            let (cos, sin) = (d / r, p / r);
            col[0] = r;
            for (li, xi) in col[1..].iter_mut().zip(&mut v[j + 1..]) {
                let l = root * *li;
                *li = cos * l + sin * *xi;
                *xi = cos * *xi - sin * l;
            }
        }
        self.moved()
    }

    /// `L L'ᵀ = L Lᵀ + v vᵀ` in place: [`Self::updated`]'s rotations at
    /// `c = 1`, to its bits (every product by `√1` is exact, so it is left
    /// out), for a factor that *is* its owner's state -- `hmm`'s factor form
    /// ([`crate::hmm`]) -- where no co-moments stand behind it to factorize
    /// afresh. So the move is neither capped nor counted, and a factor taken
    /// up from a factorization that needed jitter moves too: the matrix it
    /// holds is the state's. `false` refuses a `v` of the wrong size or
    /// not finite before anything moves, or reports a factor the rotations
    /// left with a pivot or an entry that is not a positive finite number,
    /// which then holds no meaning; either way the owner starts its matrix
    /// again.
    pub(crate) fn add_outer_in_place(&mut self, v: &mut [f64]) -> bool {
        let k = self.l.nrows();
        if v.len() != k || !v.iter().all(|x| x.is_finite()) {
            return false;
        }
        for j in 0..k {
            let Some(col) = self.l.col_mut(j).try_as_col_major_mut() else {
                return false;
            };
            let col = &mut col.as_slice_mut()[j..];
            let (d, p) = (col[0], v[j]);
            // As `updated`: over the larger of the two, so neither square
            // overflows nor underflows.
            let big = d.abs().max(p.abs());
            let (dd, pp) = (d / big, p / big);
            let r = big * (dd * dd + pp * pp).sqrt();
            let (cos, sin) = (d / r, p / r);
            col[0] = r;
            for (li, xi) in col[1..].iter_mut().zip(&mut v[j + 1..]) {
                let l = *li;
                *li = cos * l + sin * *xi;
                *xi = cos * *xi - sin * l;
            }
        }
        self.log_det = OnceLock::new();
        self.is_a_factor()
    }

    /// [`Self::add_outer_in_place`], its bits, with the check that it left
    /// a factor made as the rotations run rather than by reading `L` again:
    /// each new pivot `√(d² + p²)` positive and finite, and each rotated
    /// entry finite (summed as `l·0`, which is not a number exactly where
    /// `l` is not finite). The pass that read `L` again was a fifth of a
    /// stabilized `hmm` row at 13 features.
    pub(crate) fn add_outer_in_place_fused(&mut self, v: &mut [f64]) -> bool {
        let k = self.l.nrows();
        if v.len() != k || !v.iter().all(|x| x.is_finite()) {
            return false;
        }
        let (mut ok, mut chk) = (true, 0.0);
        for j in 0..k {
            let Some(col) = self.l.col_mut(j).try_as_col_major_mut() else {
                return false;
            };
            let col = &mut col.as_slice_mut()[j..];
            let (d, p) = (col[0], v[j]);
            let big = d.abs().max(p.abs());
            let (dd, pp) = (d / big, p / big);
            let r = big * (dd * dd + pp * pp).sqrt();
            ok &= r > 0.0 && r.is_finite();
            let (cos, sin) = (d / r, p / r);
            col[0] = r;
            for (li, xi) in col[1..].iter_mut().zip(&mut v[j + 1..]) {
                let l = *li;
                *li = cos * l + sin * *xi;
                *xi = cos * *xi - sin * l;
                chk += *li * 0.0;
            }
        }
        self.log_det = OnceLock::new();
        ok && chk == 0.0
    }

    /// The factor of `diag(a)`, `√aᵢ` on the diagonal; `None` unless every
    /// `aᵢ` is positive and finite.
    pub(crate) fn diagonal(a: &[f64]) -> Option<Self> {
        if !a.iter().all(|&x| x > 0.0 && x.is_finite()) {
            return None;
        }
        let k = a.len();
        let mut l = Mat::zeros(k, k);
        for (i, &x) in a.iter().enumerate() {
            l[(i, i)] = x.sqrt();
        }
        let f = Self {
            l,
            log_det: OnceLock::new(),
            attempts: 0,
            jitter: 0.0,
            moves: 0,
        };
        f.is_a_factor().then_some(f)
    }

    /// Every entry of `L` multiplied by `2⁻ᵉ`, `1 <= e <= 1022`: `L Lᵀ`
    /// scaled by `4⁻ᵉ`, exactly, short of an entry that leaves the normal
    /// range.
    pub(crate) fn scale_by_power_of_two(&mut self, e: u32) {
        debug_assert!((1..=1022).contains(&e));
        let by = f64::from_bits(u64::from(1023 - e) << 52);
        let k = self.l.nrows();
        for j in 0..k {
            if let Some(col) = self.l.col_mut(j).try_as_col_major_mut() {
                for x in &mut col.as_slice_mut()[j..] {
                    *x *= by;
                }
            }
        }
        self.log_det = OnceLock::new();
    }

    /// The factor of `r·I`, `√r` on the diagonal: the bits a factorization
    /// of `r·I` gives (each pivot is `√(r − 0)`), with none run. `None`
    /// unless `r` is positive and finite.
    pub(crate) fn scaled_identity(k: usize, r: f64) -> Option<Self> {
        if !(r > 0.0 && r.is_finite()) {
            return None;
        }
        let mut l = Mat::zeros(k, k);
        let s = r.sqrt();
        for i in 0..k {
            l[(i, i)] = s;
        }
        Some(Self {
            l,
            log_det: OnceLock::new(),
            attempts: 0,
            jitter: 0.0,
            moves: 0,
        })
    }

    /// This factor as a state holds it: `L` alone, with no jitter rung or
    /// count of moves, which say how a factorization was reached and mean
    /// nothing once the factor is the state ([`Self::add_outer_in_place`]).
    pub(crate) fn into_state(mut self) -> Self {
        self.attempts = 0;
        self.jitter = 0.0;
        self.moves = 0;
        self
    }

    /// `L`'s lower triangle, column by column (each column from its
    /// diagonal down): the order a state writes it in.
    pub(crate) fn lower_columns(&self) -> Vec<f64> {
        let k = self.l.nrows();
        let mut out = Vec::with_capacity(k * (k + 1) / 2);
        for j in 0..k {
            for i in j..k {
                out.push(self.l[(i, j)]);
            }
        }
        out
    }

    /// The factor whose lower triangle is `lower`, column by column
    /// ([`Self::lower_columns`]), as a state holds it ([`Self::into_state`]):
    /// `None` unless `lower` is a triangle of order `k` and a Cholesky
    /// factor, every pivot a positive finite number and every entry finite.
    pub(crate) fn of_lower_columns(k: usize, lower: &[f64]) -> Option<Self> {
        let packed = k
            .checked_add(1)
            .and_then(|n| k.checked_mul(n))
            .map(|n| n / 2);
        if packed != Some(lower.len()) {
            return None;
        }
        let mut l = Mat::zeros(k, k);
        let mut entries = lower.iter();
        for j in 0..k {
            for i in j..k {
                l[(i, j)] = *entries.next()?;
            }
        }
        let f = Self {
            l,
            log_det: OnceLock::new(),
            attempts: 0,
            jitter: 0.0,
            moves: 0,
        };
        f.is_a_factor().then_some(f)
    }

    /// `L` row-major, `k*k`, zeros above the diagonal: for a test's oracle.
    #[cfg(test)]
    pub(crate) fn lower_rows(&self) -> Vec<f64> {
        let k = self.l.nrows();
        (0..k * k).map(|ij| self.l[(ij / k, ij % k)]).collect()
    }

    /// The factor of `E·A·E` with `E = diag(e)`, every `e_i` finite and
    /// `> 0` -- `A`'s rows and columns rescaled, as a correlation matrix
    /// moves when the scales it is taken in do -- made from this one in
    /// `O(k²)`: `E·L` is lower triangular with a positive diagonal and
    /// `(E·L)(E·L)ᵀ = E·A·E`, so each entry of `L` is multiplied by its row's
    /// `e_i`, one rounding each. Allowed, and `None`, as [`Self::updated`].
    pub fn congruent(mut self, e: &[f64]) -> Option<Self> {
        let k = self.l.nrows();
        if !self.can_move() || e.len() != k || !e.iter().all(|x| *x > 0.0 && x.is_finite()) {
            return None;
        }
        for j in 0..k {
            let col = self.l.col_mut(j).try_as_col_major_mut()?.as_slice_mut();
            for (x, &ei) in col[j..].iter_mut().zip(&e[j..]) {
                *x *= ei;
            }
        }
        self.moved()
    }

    /// The bookkeeping of a move: every pivot and every entry below it a
    /// finite number and the pivots positive, or the factor is spent; the
    /// move counted; `ln det` taken again on its next read.
    fn moved(mut self) -> Option<Self> {
        if !self.is_a_factor() {
            return None;
        }
        self.moves += 1;
        self.log_det = OnceLock::new();
        Some(self)
    }

    /// Whether `L` is a Cholesky factor at all: every pivot a positive
    /// finite number and every entry below it finite. What a move must
    /// leave and a factor read from a state must hold.
    fn is_a_factor(&self) -> bool {
        let k = self.l.nrows();
        (0..k).all(|j| {
            self.l.col(j).try_as_col_major().is_some_and(|col| {
                let col = col.as_slice();
                col[j] > 0.0 && col[j..].iter().all(|x| x.is_finite())
            })
        })
    }

    /// The factor's order, `k`: the size of the matrix it factors.
    pub fn order(&self) -> usize {
        self.l.nrows()
    }

    /// Where `L`'s entries are stored: which matrix a factor was written
    /// into, for a test of a working space's reuse.
    #[cfg(test)]
    pub(crate) fn storage(&self) -> *const f64 {
        self.l.as_ptr()
    }

    /// Solve `A X = B` from the kept factor, `B` column-major `k x m`, the
    /// answer laid out the same way: the numbers [`solve_spd`] gives, to the
    /// bit, since both are this factor's two triangular solves.
    pub fn solve(&self, b: &[f64], k: usize, m: usize) -> Vec<f64> {
        debug_assert_eq!(b.len(), k * m);
        // faer's `solve` is a zeroed copy of its right-hand side solved in
        // place; this is that, on the right-hand side's own matrix, with one
        // allocation and one copy fewer.
        let mut x = Mat::from_fn(k, m, |i, j| b[j * k + i]);
        solve_in_place(&self.l, x.as_mut());
        let mut out = vec![0.0; k * m];
        for j in 0..m {
            for i in 0..k {
                out[j * k + i] = x[(i, j)];
            }
        }
        out
    }

    /// [`Self::solve`], to the bit, with the right-hand sides' matrix in
    /// `work` and the solution written into `out`: the same two triangular
    /// solves on the same numbers, so a caller that solves on a schedule
    /// allocates nothing for a shape it has held ([`QuadWork`]).
    pub(crate) fn solve_into(
        &self,
        b: &[f64],
        k: usize,
        m: usize,
        work: &mut QuadWork,
        out: &mut Vec<f64>,
    ) {
        debug_assert_eq!(b.len(), k * m);
        let x = work.columns(k, m);
        for j in 0..m {
            for (i, v) in x.col_as_slice_mut(j).iter_mut().enumerate() {
                *v = b[j * k + i];
            }
        }
        solve_in_place(&self.l, x.as_mut());
        out.clear();
        for j in 0..m {
            out.extend_from_slice(x.col_as_slice(j));
        }
    }

    /// Solve `L X = B` for column-major `B` (`k × m`), returning column-major
    /// `X` (`k × m`).
    pub(crate) fn solve_lower_cols(&self, b: &[f64], k: usize, m: usize) -> Vec<f64> {
        debug_assert_eq!(b.len(), k * m);
        let mut x = Mat::from_fn(k, m, |i, j| b[j * k + i]);
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(
            self.l.as_ref(),
            x.as_mut(),
            Par::Seq,
        );
        let mut out = vec![0.0; k * m];
        for j in 0..m {
            for i in 0..k {
                out[j * k + i] = x[(i, j)];
            }
        }
        out
    }

    /// Solve `Lᵀ X = B` for column-major `B` (`k × m`), returning column-major
    /// `X` (`k × m`).
    pub(crate) fn solve_upper_transpose_cols(&self, b: &[f64], k: usize, m: usize) -> Vec<f64> {
        debug_assert_eq!(b.len(), k * m);
        let mut x = Mat::from_fn(k, m, |i, j| b[j * k + i]);
        faer::linalg::triangular_solve::solve_upper_triangular_in_place(
            self.l.as_ref().transpose(),
            x.as_mut(),
            Par::Seq,
        );
        let mut out = vec![0.0; k * m];
        for j in 0..m {
            for i in 0..k {
                out[j * k + i] = x[(i, j)];
            }
        }
        out
    }

    /// A factor of no order and no entries, which holds no memory: what a
    /// holder that moves a real one out of a place leaves there.
    pub(crate) fn hollow() -> Self {
        Self {
            l: Mat::new(),
            log_det: OnceLock::new(),
            attempts: 0,
            jitter: 0.0,
            moves: 0,
        }
    }

    /// `A⁻¹ b` for one right-hand side, `b_i = rhs(i)` over the factor's
    /// order: [`Self::solve`]'s `solve(b, k, 1)` to the bit -- the same
    /// column, solved by the same two triangular solves -- but solved in
    /// `work`'s column, kept between calls ([`QuadWork`]), and read from it,
    /// where `solve` allocates a matrix and a vector for each. A caller that
    /// solves on a schedule allocates nothing for it.
    pub(crate) fn solve_one<'w>(
        &self,
        work: &'w mut QuadWork,
        mut rhs: impl FnMut(usize) -> f64,
    ) -> &'w [f64] {
        let x = work.column(self.l.nrows());
        for (i, v) in x.col_as_slice_mut(0).iter_mut().enumerate() {
            *v = rhs(i);
        }
        solve_in_place(&self.l, x.as_mut());
        x.col_as_slice(0)
    }

    /// `x = x₁ + λA⁻¹x₁` with `x₁ = A⁻¹b`, for one right-hand side `b_i =
    /// rhs(i)` and a ridge `λ` in `A`'s diagonal: one step of iterative
    /// refinement toward the solution without the ridge. The ridge's own
    /// shrinkage of `b`'s solution is `λA⁻¹`, and this one's its square,
    ///
    /// ```text
    /// x = (I − (λA⁻¹)²) (A − λI)⁻¹ b
    /// ```
    ///
    /// so a direction the rows determine loses nothing that shows, and one
    /// they do not (`A = λ` there) is still 0. Two solves from one factor,
    /// [`Self::solve_one`]'s both, `first` kept between calls as `work` is.
    pub(crate) fn solve_refined<'w>(
        &self,
        work: &'w mut QuadWork,
        first: &mut Vec<f64>,
        ridge: f64,
        rhs: impl FnMut(usize) -> f64,
    ) -> &'w [f64] {
        first.clear();
        first.extend_from_slice(self.solve_one(work, rhs));
        let x = work.column(self.l.nrows());
        for (x, &v) in x.col_as_slice_mut(0).iter_mut().zip(first.iter()) {
            *x = ridge * v;
        }
        solve_in_place(&self.l, x.as_mut());
        let x = x.col_as_slice_mut(0);
        for (x, &v) in x.iter_mut().zip(first.iter()) {
            *x += v;
        }
        x
    }

    /// The diagonal of `A⁻¹`: `k` solves against the identity, `O(k³)` --
    /// the order of the factorization itself, so on a solve schedule and
    /// never per row. What a coefficient's data share, `1 − λ (A⁻¹)_jj`,
    /// and the effective degrees of freedom are read from
    /// (docs/WARMUP-AND-CONVERGENCE.md §2.2).
    pub fn inverse_diagonal(&self, k: usize) -> Vec<f64> {
        let mut x = Mat::<f64>::identity(k, k);
        solve_in_place(&self.l, x.as_mut());
        (0..k).map(|i| x[(i, i)]).collect()
    }

    /// The diagonal of `A⁻²`, each the squared length of a column of `A⁻¹`, at
    /// [`Self::inverse_diagonal`]'s cost: with `λ²` the share a refined solve
    /// ([`Self::solve_refined`]) still holds back.
    pub(crate) fn inverse_squared_diagonal(&self, k: usize) -> Vec<f64> {
        let mut x = Mat::<f64>::identity(k, k);
        solve_in_place(&self.l, x.as_mut());
        (0..k)
            .map(|i| (0..k).map(|l| x[(l, i)] * x[(l, i)]).sum())
            .collect()
    }

    /// Whether [`Self::inverse_diagonal`] is sure to come out as numbers,
    /// told in `O(k²)` without taking it (docs/PLAN.md task 140). A factor
    /// faer accepts can still overflow its inverse -- a Gram near `1e-309`
    /// has pivots near `1e-155` -- and past an infinity the two triangular
    /// solves can form `∞ − ∞`. With `M(L)` the comparison matrix, `|l_jj|`
    /// on the diagonal and `−|l_ij|` off it, `|L⁻¹| ≤ M(L)⁻¹` entrywise
    /// (`L = D(I − N)` with `N` nilpotent, so `L⁻¹ = Σ Nᵖ D⁻¹`), and
    /// `M(L)⁻¹ ≥ 0`, so each of its entries is at most its row's sum,
    /// `z = M(L)⁻¹ 1`: one substitution whose terms are all nonnegative, so
    /// nothing cancels. With `b = max z` bounding every entry of `L⁻¹` and
    /// `L⁻ᵀ`, and `l` every entry of `L`, each quantity the two solves form
    /// is at most `k² · max(l, 1) · max(b, 1)²`; held to `1e300`, eight
    /// orders below overflow, nothing overflows, and past positive pivots
    /// only an infinity makes a NaN. `false` claims nothing: the diagonal
    /// may still be finite.
    ///
    /// The substitution runs by columns, over contiguous slices: once `z_i`
    /// is known, column `i` below the diagonal adds `|l_ji| · z_i` to each
    /// later row's sum. An entry of `L` that is not finite needs no check of
    /// its own: `z_i > 0`, so it makes its row's `z` infinite or NaN, which
    /// the check on each `z` refuses.
    pub fn inverse_is_finite(&self) -> bool {
        self.inverse_is_finite_in(&mut Vec::new())
    }

    /// [`Self::inverse_is_finite`], its running sums formed in `z`, kept
    /// between calls by a caller that certifies a factor on a schedule.
    pub(crate) fn inverse_is_finite_in(&self, z: &mut Vec<f64>) -> bool {
        let l = self.l.as_ref();
        let k = l.nrows();
        z.clear();
        z.resize(k, 1.0);
        let mut l_max = 1.0f64;
        for i in 0..k {
            let Some(col) = l.col(i).try_as_col_major() else {
                return false;
            };
            let col = col.as_slice();
            let d = col[i];
            if !(d > 0.0 && d.is_finite()) {
                return false;
            }
            let zi = z[i] / d;
            if zi.is_nan() || zi > 1e150 {
                return false;
            }
            z[i] = zi;
            l_max = l_max.max(d);
            for (s, &v) in z[i + 1..].iter_mut().zip(&col[i + 1..]) {
                let v = v.abs();
                l_max = l_max.max(v);
                *s += v * zi;
            }
        }
        let b = z.iter().fold(1.0f64, |a, &v| a.max(v));
        let k = k as f64;
        k * k * l_max * b * b <= 1e300
    }

    /// Quadratic forms `d_jᵀ A⁻¹ d_j` for the `m` column vectors of `d`
    /// (column-major `k x m`), each clamped at zero: it is a squared norm,
    /// and rounding in the solve must not hand the caller a negative one.
    /// The form of a vector holding a NaN is NaN, never 0, and the caller
    /// refuses its row (`clamp_rounding`; task 181).
    pub fn quad_forms(&self, d: &[f64], k: usize, m: usize) -> Vec<f64> {
        debug_assert_eq!(d.len(), k * m);
        let mut x = Mat::from_fn(k, m, |i, j| d[j * k + i]);
        solve_in_place(&self.l, x.as_mut());
        let mut q = vec![0.0; m];
        for (j, qj) in q.iter_mut().enumerate() {
            let mut acc = 0.0;
            for i in 0..k {
                acc += d[j * k + i] * x[(i, j)];
            }
            *qj = clamp_rounding(acc);
        }
        q
    }

    /// `dᵀ A⁻¹ d` for one vector `d` of the factor's order, clamped at zero
    /// and NaN for a `d` holding one, as [`Self::quad_forms`] has it:
    /// `quad_forms(d, k, 1)[0]` to the bit -- the same column, solved by the
    /// same two triangular solves, summed in the same order -- but solved in
    /// `work`, a column kept between calls, where `quad_forms` allocates a
    /// matrix and a vector for each. A caller reading one form a row, as a
    /// quantile nudge does, allocates nothing for it (task 170).
    pub(crate) fn quad_form(&self, d: &[f64], work: &mut QuadWork) -> f64 {
        let k = self.l.nrows();
        debug_assert_eq!(d.len(), k);
        let x = work.column(k);
        for (i, &di) in d.iter().enumerate() {
            x[(i, 0)] = di;
        }
        solve_in_place(&self.l, x.as_mut());
        let mut acc = 0.0;
        for (i, &di) in d.iter().enumerate() {
            acc += di * x[(i, 0)];
        }
        clamp_rounding(acc)
    }

    /// `dᵀ A⁻¹ d` as `|L⁻¹ d|²`: one forward substitution, `k²/2`
    /// multiply-adds where [`Self::quad_form`]'s two solves take `k²`, run by
    /// columns over contiguous slices of `L`. Not [`Self::quad_form`]'s bits:
    /// the identification rule reads it and nothing else does (PLAN 538 Q6).
    /// NaN for a `d` holding one.
    pub(crate) fn forward_norm2(&self, d: &[f64], work: &mut Vec<f64>) -> f64 {
        let k = self.l.nrows();
        debug_assert_eq!(d.len(), k);
        work.clear();
        work.extend_from_slice(d);
        let mut acc = 0.0;
        for j in 0..k {
            let col = self.l.col_as_slice(j);
            let xj = work[j] / col[j];
            acc += xj * xj;
            for (w, &l) in work[j + 1..].iter_mut().zip(&col[j + 1..]) {
                *w -= l * xj;
            }
        }
        acc
    }

    /// `tr(A⁻¹) = ‖L⁻¹‖_F²`, each column of `L⁻¹` by a forward substitution
    /// that starts at its diagonal, the zeros above it skipped: `k³/6`
    /// multiply-adds, where [`Self::inverse_diagonal`] solves the identity
    /// twice over in `k³`.
    pub(crate) fn inverse_trace(&self, work: &mut Vec<f64>) -> f64 {
        let k = self.l.nrows();
        let mut tr = 0.0;
        for c in 0..k {
            work.clear();
            work.resize(k - c, 0.0);
            work[0] = 1.0;
            for j in c..k {
                let col = self.l.col_as_slice(j);
                let xj = work[j - c] / col[j];
                tr += xj * xj;
                for (w, &l) in work[j - c + 1..].iter_mut().zip(&col[j + 1..]) {
                    *w -= l * xj;
                }
            }
        }
        tr
    }

    /// `dᵀ A⁻¹ d` from one solve in `work`'s kept column, summed as an
    /// iterator's `sum` of the products: what [`solve_spd_ridged`]'s solution
    /// dotted with `d` that way gives, to the bit, with nothing allocated
    /// once `work` holds a column of this order. Unclamped, unlike
    /// [`Self::quad_form`]: the caller reads the sign of a zero and a NaN as
    /// it did.
    pub(crate) fn solve_dot(&self, d: &[f64], work: &mut QuadWork) -> f64 {
        let k = self.l.nrows();
        debug_assert_eq!(d.len(), k);
        let x = work.column(k);
        for (i, &di) in d.iter().enumerate() {
            x[(i, 0)] = di;
        }
        solve_in_place(&self.l, x.as_mut());
        d.iter()
            .enumerate()
            .map(|(i, di)| di * x[(i, 0)])
            .sum::<f64>()
    }

    /// [`Self::quad_forms`] written into `out`, the `m` vectors solved in
    /// `work`'s kept `k × m` matrix: the same matrix, filled the same way,
    /// solved by the same triangular solves and summed in the same order,
    /// so the same forms to the bit, where `quad_forms` allocates a matrix
    /// and a vector for each call. Once `work` and `out` have held `m`
    /// forms of order `k`, a call allocates nothing ([`crate::Hmm`]'s
    /// shared covariance, a factorization and `m` forms a row; task 316).
    pub(crate) fn quad_forms_into(
        &self,
        d: &[f64],
        k: usize,
        m: usize,
        work: &mut QuadWork,
        out: &mut Vec<f64>,
    ) {
        debug_assert_eq!(d.len(), k * m);
        let x = work.columns(k, m);
        for j in 0..m {
            for i in 0..k {
                x[(i, j)] = d[j * k + i];
            }
        }
        solve_in_place(&self.l, x.as_mut());
        out.clear();
        for j in 0..m {
            let mut acc = 0.0;
            for i in 0..k {
                acc += d[j * k + i] * x[(i, j)];
            }
            out.push(clamp_rounding(acc));
        }
    }
}

/// A copy is the same factor; `clone_from` writes it into the matrix the
/// target holds where that is of the same order, so an owner that keeps a
/// copy of each new factor ([`crate::Robust`]'s band systems) allocates
/// nothing for it.
impl Clone for SpdFactor {
    fn clone(&self) -> Self {
        Self {
            l: self.l.clone(),
            log_det: self.log_det.clone(),
            attempts: self.attempts,
            jitter: self.jitter,
            moves: self.moves,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        if self.l.nrows() == source.l.nrows() && self.l.ncols() == source.l.ncols() {
            self.l.copy_from(&source.l);
        } else {
            self.l = source.l.clone();
        }
        self.log_det = source.log_det.clone();
        self.attempts = source.attempts;
        self.jitter = source.jitter;
        self.moves = source.moves;
    }
}

/// A quantity that cannot be negative -- a quadratic form as the solves
/// leave it, a variance as the moments do -- with rounding below zero lifted
/// to `+0.0`, and a NaN kept. A negative one is rounding, and the caller
/// must not be handed it. The clamp was `max(0.0)`, and `f64::max` returns
/// its other argument when one is NaN: a vector holding a NaN read as a form
/// of 0, a row sitting on every mean, which `bocpd` learned until task 179
/// checked for it (task 181), and a NaN variance as a column with no spread
/// (task 182). A NaN in a model's state never washes out (CLAUDE.md hard
/// rule 9); kept, it reaches the caller, which refuses the row by its own
/// rule.
///
/// For every number but `-0.0` this is `v.max(0.0)` to the bit, infinities
/// included. `-0.0`, which `f64::max` may order either way against `0.0`,
/// is `+0.0` here. Neither a form nor a moment the updates write is ever
/// `-0.0`: each is a sum begun at `+0.0`, and under rounding to nearest a
/// sum is `-0.0` only when both its terms are.
pub(crate) fn clamp_rounding(v: f64) -> f64 {
    if v <= 0.0 { 0.0 } else { v }
}

/// The working space of [`SpdFactor::quad_form`]: one column, faer's own
/// matrix as `quad_forms` makes it, made on first use, kept between calls
/// and made again when the factor's order differs. What it holds between
/// calls is the last form's solution ([`Self::solution`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct QuadWork(Option<Mat<f64>>);

impl QuadWork {
    /// The kept matrix's every entry NaN (`ewridge`'s poisoned solves,
    /// review 584, M9-13).
    #[cfg(test)]
    pub(crate) fn poison(&mut self) {
        if let Some(m) = &mut self.0 {
            for j in 0..m.ncols() {
                for i in 0..m.nrows() {
                    m[(i, j)] = f64::NAN;
                }
            }
        }
    }

    /// `A⁻¹ d` of the last [`SpdFactor::quad_form`], as its solve left it;
    /// empty before the first call.
    pub(crate) fn solution(&self) -> &[f64] {
        self.0.as_ref().map_or(&[], |x| x.col_as_slice(0))
    }

    /// The order of the kept column, `None` before the first call.
    pub(crate) fn order(&self) -> Option<usize> {
        self.0.as_ref().map(Mat::nrows)
    }

    /// The column, of `k` rows: the kept one, or a new one where the kept
    /// one is of another order.
    fn column(&mut self, k: usize) -> &mut Mat<f64> {
        self.columns(k, 1)
    }

    /// `m` columns of `k` rows: the kept matrix, or a new one where the
    /// kept one is of another shape.
    fn columns(&mut self, k: usize, m: usize) -> &mut Mat<f64> {
        if self
            .0
            .as_ref()
            .is_none_or(|x| x.nrows() != k || x.ncols() != m)
        {
            self.0 = Some(Mat::zeros(k, m));
        }
        self.0.as_mut().expect("the matrix is made above")
    }
}

/// Two factors are equal when they are one matrix with one history: the
/// same entries of `L`, jitter and moves. `ln det` is a cache of the
/// entries, taken on first read, and is not compared.
impl PartialEq for SpdFactor {
    fn eq(&self, other: &Self) -> bool {
        let k = self.l.nrows();
        k == other.l.nrows()
            && self.attempts == other.attempts
            && self.jitter == other.jitter
            && self.moves == other.moves
            && (0..k).all(|j| (j..k).all(|i| self.l[(i, j)] == other.l[(i, j)]))
    }
}

/// An [`SpdFactor`] as a state holds it (task 170): its order, `L`'s lower
/// triangle packed column by column, the jitter rung and the shift it put on
/// the diagonal, and the moves made since the factorization. Read back, it
/// is the same factor, never factorized again: the same matrix, a jittered
/// one still refusing every move, a moved one with the moves it has left
/// under [`SpdFactor::MAX_MOVES`]. `ln det` is a cache and is not written; a
/// read takes it afresh (no logarithm reaches a state). The floats are
/// written with [`crate::humanfloat`], which a state's JSON export reads
/// back to the bit.
#[derive(Serialize, Deserialize)]
struct SpdFactorState {
    order: usize,
    #[serde(with = "crate::humanfloat::vec_f64_or_tag")]
    lower: Vec<f64>,
    attempts: u32,
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    jitter: f64,
    moves: u32,
}

impl From<SpdFactor> for SpdFactorState {
    fn from(f: SpdFactor) -> Self {
        let k = f.l.nrows();
        let mut lower = Vec::with_capacity(k * (k + 1) / 2);
        for j in 0..k {
            for i in j..k {
                lower.push(f.l[(i, j)]);
            }
        }
        Self {
            order: k,
            lower,
            attempts: f.attempts,
            jitter: f.jitter,
            moves: f.moves,
        }
    }
}

/// A factor read from a state is refused unless it is one this module could
/// have made: `L`'s lower triangle complete for its order, every pivot a
/// positive finite number and every entry finite; a jitter rung on the
/// ladder, with a shift that is 0 exactly when the rung is the first; and
/// no more moves than the cap, none at all on a jittered factor, which is
/// never moved. A damaged one is refused by name rather than read as a
/// matrix that is not positive definite.
impl TryFrom<SpdFactorState> for SpdFactor {
    type Error = String;

    fn try_from(st: SpdFactorState) -> Result<Self, String> {
        let k = st.order;
        // `k + 1` checked too: at `usize::MAX` it overflowed before the
        // product was (review 2026-10-06, CA3).
        let packed = k
            .checked_add(1)
            .and_then(|n| k.checked_mul(n))
            .map(|n| n / 2);
        if packed != Some(st.lower.len()) {
            return Err(format!(
                "a saved fit of {k} columns has {} entries, the wrong number for its size. Load an \
                 undamaged copy of the state file, or rebuild it from its input.",
                st.lower.len()
            ));
        }
        if st.attempts as usize >= JITTER.len() {
            return Err(
                "a saved fit holds values no fit could have. Load an undamaged copy of the state \
                 file, or rebuild it from its input."
                    .into(),
            );
        }
        if !(st.jitter >= 0.0 && st.jitter.is_finite()) || (st.attempts == 0) != (st.jitter == 0.0)
        {
            return Err(
                "a saved fit holds values no fit could have. Load an undamaged copy of the state \
                 file, or rebuild it from its input."
                    .into(),
            );
        }
        if st.moves > Self::MAX_MOVES || (st.moves > 0 && st.attempts > 0) {
            return Err(
                "a saved fit holds values no fit could have. Load an undamaged copy of the state \
                 file, or rebuild it from its input."
                    .into(),
            );
        }
        let mut l = Mat::zeros(k, k);
        let mut entries = st.lower.iter();
        for j in 0..k {
            for i in j..k {
                l[(i, j)] = *entries.next().expect("the length is checked above");
            }
        }
        let f = Self {
            l,
            log_det: OnceLock::new(),
            attempts: st.attempts,
            jitter: st.jitter,
            moves: st.moves,
        };
        if !f.is_a_factor() {
            return Err(
                "a saved fit has an entry that is not finite, or is not positive where it must \
                 be. Load an undamaged copy of the state file, or rebuild it from its input."
                    .into(),
            );
        }
        Ok(f)
    }
}

/// Quadratic forms `d_jᵀ A⁻¹ d_j` for the `m` column vectors of `d`
/// (column-major `k x m`) together with `ln det A`, both from one Cholesky
/// factorization of the symmetric positive definite `A` (row-major `k*k`).
/// Retries with the same escalating diagonal jitter as [`solve_spd`], so
/// the log-determinant is that of the matrix actually factorized; returns
/// `(quad_forms, log_det, jitter_attempts)`, or `None` if every jitter fails.
/// A quadratic form is clamped at zero: it is a squared norm, and rounding in
/// the solve must not hand the caller a negative one. The form of a column
/// holding a NaN is NaN, never 0, and the caller refuses its row (task 181).
/// [`SpdFactor`] is the same computation split so the factor can be kept.
pub fn quad_forms_logdet(a: &[f64], d: &[f64], k: usize, m: usize) -> Option<(Vec<f64>, f64, u32)> {
    let f = SpdFactor::of(a, k)?;
    Some((f.quad_forms(d, k, m), f.log_det(), f.attempts))
}

/// `beta · [1, x]` when `fit_intercept`, else `beta · x`.
///
/// For `n < 4` slopes this sums left to right (identical to `v2.1.0`); for
/// `n >= 4` slopes it uses four independent accumulators, slope `i` into
/// accumulator `i mod 4` in order, folded pairwise (`rem + ((s0 + s1) + (s2 + s3))`), breaking the serial
/// floating-point dependency chain while keeping one fixed IEEE-754 order on
/// every platform. Both `step` and `predict` call this so they match to the
/// bit.
///
/// The main loop takes eight slopes an iteration, each accumulator adding
/// its two products in chunk order, so the sums are the four-chunk loop's to
/// the bit. Written four slopes an iteration, the loop is vectorized by LLVM
/// across iterations with each accumulator reduced in strict order, lane by
/// lane (on arm64, `ld4` deinterleaves and a scalar add per product): from
/// 32 slopes up that ran slower than the serial sum, and it made `pa` 2-6%
/// slower end to end on arm64 (PLAN 666 pa arm64). Eight a time it is
/// vectorized within the iteration instead: 2.4-3x faster than the
/// four-slope loop at 32-256 slopes, and faster than the serial sum from 4.
///
/// Out of line by default so multi-call-site callers (`ewridge`, `lasso`,
/// `glm`) do not bloat; hot tight-loop callers (`huber_refit::fitted`,
/// `robust::slot_predictions_into`, `pa::step_row_into`) use
/// [`dot_aug_inline`], which shares this exact body bit for bit.
pub(crate) fn dot_aug(beta: &[f64], x: &[f64], fit_intercept: bool) -> f64 {
    dot_aug_inline(beta, x, fit_intercept)
}

/// Always-inlined twin of [`dot_aug`] for tight refit and single-slot step
/// loops. Bit-identical to [`dot_aug`].
#[inline(always)]
pub(crate) fn dot_aug_inline(beta: &[f64], x: &[f64], fit_intercept: bool) -> f64 {
    let (acc0, slopes) = if fit_intercept {
        (beta[0], &beta[1..])
    } else {
        (0.0, beta)
    };
    let n = slopes.len().min(x.len());
    let (slopes, x) = (&slopes[..n], &x[..n]);
    if n < 4 {
        let mut acc = acc0;
        for (&b, &xi) in slopes.iter().zip(x) {
            acc += xi * b;
        }
        return acc;
    }
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let (b_eights, b_r) = slopes.as_chunks::<8>();
    let (x_eights, x_r) = x.as_chunks::<8>();
    for (bc, xc) in b_eights.iter().zip(x_eights) {
        s0 += xc[0] * bc[0];
        s1 += xc[1] * bc[1];
        s2 += xc[2] * bc[2];
        s3 += xc[3] * bc[3];
        s0 += xc[4] * bc[4];
        s1 += xc[5] * bc[5];
        s2 += xc[6] * bc[6];
        s3 += xc[7] * bc[7];
    }
    let (b_chunks, b_rem) = b_r.as_chunks::<4>();
    let (x_chunks, x_rem) = x_r.as_chunks::<4>();
    for (bc, xc) in b_chunks.iter().zip(x_chunks) {
        s0 += xc[0] * bc[0];
        s1 += xc[1] * bc[1];
        s2 += xc[2] * bc[2];
        s3 += xc[3] * bc[3];
    }
    let mut rem = acc0;
    for (&b, &xi) in b_rem.iter().zip(x_rem) {
        rem += xi * b;
    }
    rem + ((s0 + s1) + (s2 + s3))
}

mod condition;
pub(crate) use condition::{OverMoments, digit_limit, norm1_estimate, pivots_hold};
mod inverse_columns;
pub(crate) use inverse_columns::WIDE_SHARES;
/// The wide systems the tests of the columns' diagonal are run on, and how
/// often it was taken, for the tests of the model that reads it.
#[cfg(test)]
pub(crate) mod wide_cases {
    pub(crate) use super::inverse_columns::COLUMNS_TAKEN;
    pub(crate) use super::inverse_columns::tests::{DESIGNS, Design, Normal, rows, ulp};
}
#[cfg(test)]
pub(crate) mod condition_switches {
    pub(crate) use super::condition::{SHORTCUT_OFF, SHORTCUTS, ridge_holds};
}

#[cfg(test)]
mod ax_tests;
#[cfg(test)]
#[path = "solve/kept_factor_tests.rs"]
mod kept_factor_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod pool_tests;
#[cfg(test)]
mod quad_work_tests;
#[cfg(test)]
mod small_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// A positive definite matrix whose trace is past the largest double
    /// factorizes (review 2026-11-23, SOLVE-1): at `diag(1e308, 1e308)` the
    /// trace was infinite, the first rung's jitter `0 · ∞` NaN, and every
    /// rung's factor failed, the solve with them. The mean diagonal is read
    /// as the mean of the entries over `k` there, and the first rung adds
    /// nothing, as it does everywhere.
    #[test]
    fn a_trace_past_the_largest_double_factorizes() {
        let a = [1e308, 0.0, 0.0, 1e308];
        let (x, attempts) = solve_spd(&a, &[1e308, 2e307], 2, 1).expect("a solve");
        assert_eq!(attempts, 0);
        // Through the Cholesky factor's square roots: to a rounding.
        assert!(
            (x[0] - 1.0).abs() < 1e-15 && (x[1] - 0.2).abs() < 1e-15,
            "{x:?}"
        );
        let f = SpdFactor::of(&a, 2).expect("a factor");
        assert_eq!(f.jitter(), 0.0);
        let c = [1e308, 0.0, 1e308];
        let mut sc = FactorWork::default();
        assert!(sc.factor_ridged(&c, 0.0, 2).is_some(), "the ridged form");
    }
    use crate::oracle::CanonBits;

    /// [`FactorWork::refactor_shifted`] leaves the factor of the matrix
    /// with the diagonal added, of either sign: `L Lᵀ` within a few units
    /// of rounding of it (carried in 512 bits, `crate::oracle::exact`), its
    /// quadratic form and `ln det` faer's LU's of the sum (`crate::oracle`),
    /// and where every step is up, the factor that one rank-one update along
    /// each axis reaches ([`SpdFactor::add_outer_in_place`]), to rounding. Below 64 features and above, where the factorization goes
    /// by blocks. A diagonal that takes more than a coordinate holds is
    /// refused and moves nothing, and so is one of the wrong length.
    #[test]
    fn a_diagonal_added_by_one_factorization() {
        let mut s = 29u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut work = FactorWork::default();
        for k in [1, 4, 13, 32, 70] {
            let b: Vec<f64> = (0..k * k).map(|_| next()).collect();
            let mut a = vec![0.0; k * k];
            for i in 0..k {
                for j in 0..k {
                    a[i * k + j] = (0..k).map(|t| b[i * k + t] * b[j * k + t]).sum::<f64>()
                        + if i == j { 0.5 } else { 0.0 };
                }
            }
            let f0 = SpdFactor::of(&a, k).unwrap().into_state();
            let llt = |f: &SpdFactor| {
                let l = f.lower_rows();
                let mut m = vec![0.0; k * k];
                for r in 0..k {
                    for c in 0..k {
                        m[r * k + c] = (0..k).map(|t| l[r * k + t] * l[c * k + t]).sum();
                    }
                }
                m
            };
            let held = llt(&f0);
            for sign in [1.0, -1.0] {
                // Up by as much as 2 a coordinate, or down by under the 0.5
                // every coordinate holds beside a positive semidefinite part.
                let add: Vec<f64> = (0..k)
                    .map(|_| {
                        let u = next() + 0.5;
                        if sign > 0.0 { 2.0 * u } else { -0.45 * u }
                    })
                    .collect();
                let mut f = f0.clone();
                // Twice, so the second writes over the first's kept matrix.
                for round in 0..2 {
                    f = f0.clone();
                    assert!(work.refactor_shifted(&mut f, &add), "{k} {sign} {round}");
                }
                let mut want = held.clone();
                for (j, q) in add.iter().enumerate() {
                    want[j * k + j] += q;
                }
                let off =
                    crate::oracle::exact::Recursion::of(&want).off_factor(&f.lower_rows(), 1.0);
                assert!(off < 64.0, "{k} {sign}: {off} units of rounding off");
                let delta: Vec<f64> = (0..k).map(|_| next()).collect();
                let (q, ld) = (
                    crate::oracle::quad_form(&want, &delta),
                    crate::oracle::log_det(&want),
                );
                let got = f.quad_form(&delta, &mut QuadWork::default());
                assert!((got - q).abs() <= 1e-11 * q, "{k} {sign}: {got} {q}");
                assert!((f.log_det() - ld).abs() <= 1e-11 * k as f64, "{k} {sign}");
                assert_eq!((f.attempts(), f.jitter(), f.moves()), (0, 0.0, 0));
                if sign > 0.0 {
                    let mut axis = f0.clone();
                    for (j, q) in add.iter().enumerate() {
                        let mut e = vec![0.0; k];
                        e[j] = q.sqrt();
                        assert!(axis.add_outer_in_place(&mut e));
                    }
                    let (x, y) = (axis.lower_rows(), f.lower_rows());
                    let apart = x
                        .iter()
                        .zip(&y)
                        .map(|(p, q)| (p - q).abs())
                        .fold(0.0, f64::max);
                    assert!(apart < 1e-12 * (k as f64), "{k}: {apart:e}");
                }
            }
            let mut f = f0.clone();
            let mut too_much = vec![0.0; k];
            too_much[k / 2] = -1.01 * a[(k / 2) * k + k / 2];
            assert!(!work.refactor_shifted(&mut f, &too_much), "{k}");
            assert_eq!(f, f0, "{k}: refused before moving");
            assert!(!work.refactor_shifted(&mut f, &vec![0.0; k + 1]), "{k}");
            let mut nan = vec![0.0; k];
            nan[0] = f64::NAN;
            assert!(!work.refactor_shifted(&mut f, &nan), "{k}");
            assert_eq!(f, f0, "{k}: a NaN refused before moving");
        }
    }

    /// [`FactorWork::refactor_shifted_full`] of a factor and a symmetric
    /// matrix given as its packed lower triangle is the factor of the sum:
    /// within 64 units of rounding of it (`crate::oracle::exact`'s 512-bit
    /// matrix), its quadratic form and `ln det` faer's eigensolver's of the
    /// sum (`crate::oracle`). A matrix that is a diagonal moves the factor
    /// as [`FactorWork::refactor_shifted`] moves it, to the bit. Below 64
    /// features and above. A sum that is not positive definite is refused
    /// and moves nothing, and so is a triangle of the wrong length.
    /// [`FactorWork::factor_shrunk_toward`] of `m·C + R·G·R` is
    /// [`SpdFactor::of`] of that square, to the bit.
    #[test]
    fn a_matrix_added_by_one_factorization() {
        let mut s = 31u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut work = FactorWork::default();
        for k in [1, 4, 13, 32, 70] {
            let mut gram = |ridge: f64| {
                let b: Vec<f64> = (0..k * k).map(|_| next()).collect();
                let mut a = vec![0.0; k * k];
                for i in 0..k {
                    for j in 0..k {
                        a[i * k + j] = (0..k).map(|t| b[i * k + t] * b[j * k + t]).sum::<f64>()
                            + if i == j { ridge } else { 0.0 };
                    }
                }
                a
            };
            let (a, g) = (gram(0.5), gram(0.25));
            let pack = |m: &[f64], scale: f64| -> Vec<f64> {
                (0..k)
                    .flat_map(|i| (0..=i).map(move |j| (i, j)))
                    .map(|(i, j)| scale * m[i * k + j])
                    .collect()
            };
            let f0 = SpdFactor::of(&a, k).unwrap().into_state();
            let l = f0.lower_rows();
            let mut held = vec![0.0; k * k];
            for r in 0..k {
                for c in 0..k {
                    held[r * k + c] = (0..k).map(|t| l[r * k + t] * l[c * k + t]).sum();
                }
            }
            // Up by a positive definite matrix, and down by a part of what
            // the factor holds.
            for (what, add) in [("up", pack(&g, 1.0)), ("down", pack(&a, -0.4))] {
                let mut f = f0.clone();
                for round in 0..2 {
                    f = f0.clone();
                    assert!(
                        work.refactor_shifted_full(&mut f, &add),
                        "{k} {what} {round}"
                    );
                }
                let mut want = held.clone();
                let mut at = 0;
                for i in 0..k {
                    for j in 0..=i {
                        want[i * k + j] += add[at];
                        if i != j {
                            want[j * k + i] += add[at];
                        }
                        at += 1;
                    }
                }
                let off =
                    crate::oracle::exact::Recursion::of(&want).off_factor(&f.lower_rows(), 1.0);
                assert!(off < 64.0, "{k} {what}: {off} units of rounding off");
                let delta: Vec<f64> = (0..k).map(|_| next()).collect();
                let (q, ld) = (
                    crate::oracle::quad_form(&want, &delta),
                    crate::oracle::log_det(&want),
                );
                let got = f.quad_form(&delta, &mut QuadWork::default());
                assert!((got - q).abs() <= 1e-10 * q, "{k} {what}: {got} {q}");
                assert!((f.log_det() - ld).abs() <= 1e-11 * k as f64, "{k} {what}");
                assert_eq!((f.attempts(), f.jitter(), f.moves()), (0, 0.0, 0));
            }
            // A diagonal, as the diagonal's own step adds it.
            let diag: Vec<f64> = (0..k).map(|_| next() + 0.75).collect();
            let mut full = vec![0.0; crate::ewcov::row_at(k)];
            for (i, q) in diag.iter().enumerate() {
                full[crate::ewcov::row_at(i) + i] = *q;
            }
            let (mut x, mut y) = (f0.clone(), f0.clone());
            assert!(work.refactor_shifted(&mut x, &diag));
            assert!(work.refactor_shifted_full(&mut y, &full));
            assert_eq!(x, y, "{k}");
            // Refused, the factor unmoved.
            let mut f = f0.clone();
            assert!(!work.refactor_shifted_full(&mut f, &pack(&a, -1.01)), "{k}");
            assert_eq!(f, f0, "{k}: refused before moving");
            let long = vec![0.0; crate::ewcov::row_at(k) + 1];
            assert!(
                !work.refactor_shifted_full(&mut f, &long),
                "{k}: a wrong length"
            );
            let mut nan = pack(&g, 1.0);
            nan[0] = f64::NAN;
            assert!(!work.refactor_shifted_full(&mut f, &nan), "{k}");
            assert_eq!(f, f0, "{k}: a NaN refused before moving");
            // `m·C + R·G·R`, the square `SpdFactor::of` reads.
            let (c, gp) = (pack(&a, 1.0), pack(&g, 1.0));
            let r: Vec<f64> = (0..k).map(|_| next() + 1.0).collect();
            let m = 0.375;
            let mut square = vec![0.0; k * k];
            for i in 0..k {
                for j in 0..=i {
                    square[i * k + j] = m * a[i * k + j] + (r[i] * r[j]) * g[i * k + j];
                }
            }
            let want = SpdFactor::of(&square, k).unwrap();
            for _ in 0..2 {
                let got = work.factor_shrunk_toward(&c, m, &r, &gp, k).unwrap();
                assert_eq!(got, want, "{k}");
                assert_eq!((got.attempts(), got.jitter()), (0, 0.0));
                work.give(got);
            }
        }
    }

    /// The packed lower triangle `C` and the square `m·C + diag(add)` (or
    /// `m·C + R·G·R`) the shrunk factorizations read, for a test.
    fn shrunk_square(
        k: usize,
        c: &[f64],
        m: f64,
        add: Option<&[f64]>,
        toward: Option<(&[f64], &[f64])>,
    ) -> Vec<f64> {
        let mut a = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..=i {
                let at = crate::ewcov::row_at(i) + j;
                let mut v = m * c[at];
                if let Some((r, g)) = toward {
                    v += (r[i] * r[j]) * g[at];
                }
                if i == j {
                    v += add.map_or(0.0, |add| add[i]);
                }
                a[i * k + j] = v;
                a[j * k + i] = v;
            }
        }
        a
    }

    /// The jitter ladder of the shrunk factorizations: a matrix that is not
    /// positive definite gets `eps · trace/k` on its diagonal, `trace/k` the
    /// mean diagonal of the matrix as it is (read as 1 where the trace is
    /// not positive), at the first rung of [`JITTER`] that makes it one; and
    /// what is factorized is that matrix plus the jitter, not minus it.
    #[test]
    fn the_shrunk_factorizations_jitter_by_the_mean_diagonal() {
        let k = 4;
        let v = [1.0, 2.0, 3.0, -1.5];
        let w = [0.5, -1.0, 2.0, 1.0];
        let pack = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
            (0..k)
                .flat_map(|i| (0..=i).map(move |j| (i, j)))
                .map(|(i, j)| f(i, j))
                .collect()
        };
        let c = pack(&|i, j| v[i] * v[j]);
        let m = 0.5;
        let mut work = FactorWork::default();

        // `m·C + diag(add)`: rank one, with a hole of 1e-8 under it that the
        // third rung of the ladder (1e-6 of the mean diagonal) covers.
        let add = [0.0, 0.0, 0.0, -1e-8];
        let mean_diag = |a: &[f64]| (0..k).map(|i| a[i * k + i]).sum::<f64>() / k as f64;
        let square = shrunk_square(k, &c, m, Some(&add), None);
        let f = work
            .factor_shrunk(&c, m, &add, k)
            .expect("a jitter covers it");
        assert!(f.attempts() >= 1);
        assert_eq!(
            f.jitter(),
            mean_diag(&square) * JITTER[f.attempts() as usize]
        );
        let mut want = square.clone();
        for i in 0..k {
            want[i * k + i] += f.jitter();
        }
        let off = crate::oracle::exact::Recursion::of(&want).off_factor(&f.lower_rows(), 1.0);
        assert!(off < 64.0, "{off} units of rounding off");

        // `m·C + R·G·R`, the same shape of hole.
        let r = [1.0, 0.5, 2.0, 1.5];
        let mut g = pack(&|i, j| w[i] * w[j]);
        g[crate::ewcov::row_at(3) + 3] -= 1e-8;
        let square = shrunk_square(k, &c, m, None, Some((&r, &g)));
        let f = work
            .factor_shrunk_toward(&c, m, &r, &g, k)
            .expect("a jitter covers it");
        assert!(f.attempts() >= 1);
        assert_eq!(
            f.jitter(),
            mean_diag(&square) * JITTER[f.attempts() as usize]
        );
        let mut want = square.clone();
        for i in 0..k {
            want[i * k + i] += f.jitter();
        }
        let off = crate::oracle::exact::Recursion::of(&want).off_factor(&f.lower_rows(), 1.0);
        assert!(off < 64.0, "{off} units of rounding off");

        // No trace to read: the matrix of nothing is `1e-12` of 1 on its
        // diagonal, at the first rung that is not 0.
        let zero = vec![0.0; crate::ewcov::row_at(k)];
        let f = work.factor_shrunk(&zero, m, &[0.0; 4], k).expect("jitter");
        assert_eq!((f.attempts(), f.jitter()), (1, 1e-12));
        let f = work
            .factor_shrunk_toward(&zero, m, &r, &zero, k)
            .expect("jitter");
        assert_eq!((f.attempts(), f.jitter()), (1, 1e-12));
    }

    /// The shrunk factorizations write into whatever matrix they are handed,
    /// of any shape, and leave `k × k`: a matrix one row or one column too
    /// large is made over, not written into.
    #[test]
    fn the_shrunk_factorizations_remake_a_matrix_of_the_wrong_shape() {
        let k = 4;
        let v = [1.0, 2.0, 3.0, -1.5];
        let c: Vec<f64> = (0..k)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| v[i] * v[j])
            .collect();
        let add = [1.0, 2.0, 0.5, 3.0];
        let r = [1.0, 0.5, 2.0, 1.5];
        let g: Vec<f64> = (0..k)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| if i == j { 2.0 } else { 0.25 })
            .collect();
        let m = 0.75;
        let mut chol = CholWork::default();
        let lower = |l: &Mat<f64>| {
            assert_eq!((l.nrows(), l.ncols()), (k, k));
            (0..k * k)
                .map(|ij| l[(ij / k, ij % k)])
                .collect::<Vec<f64>>()
        };
        for shape in [
            (0, 0),
            (k, k),
            (k + 1, k),
            (k, k + 1),
            (k + 1, k + 1),
            (2, 2),
        ] {
            let mut l = Mat::from_fn(shape.0, shape.1, |_, _| 7.0);
            let (attempts, jitter) =
                factorize_shrunk_into(&c, m, &add, k, &mut l, &mut chol).expect("positive");
            assert_eq!((attempts, jitter), (0, 0.0), "{shape:?}");
            let want = shrunk_square(k, &c, m, Some(&add), None);
            let off = crate::oracle::exact::Recursion::of(&want).off_factor(&lower(&l), 1.0);
            assert!(off < 64.0, "{shape:?}: {off}");

            let mut l = Mat::from_fn(shape.0, shape.1, |_, _| 7.0);
            let (attempts, jitter) =
                factorize_shrunk_toward_into(&c, m, &r, &g, k, &mut l, &mut chol)
                    .expect("positive");
            assert_eq!((attempts, jitter), (0, 0.0), "{shape:?} toward");
            let want = shrunk_square(k, &c, m, None, Some((&r, &g)));
            let off = crate::oracle::exact::Recursion::of(&want).off_factor(&lower(&l), 1.0);
            assert!(off < 64.0, "{shape:?} toward: {off}");
        }
    }

    /// A shift whose sum has a pivot beyond the doubles is refused with the
    /// factor unmoved, though the factorization itself ran: the factor it
    /// would leave is not one.
    #[test]
    fn a_shift_to_infinity_is_refused_and_moves_nothing() {
        let k = 3;
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.0];
        let f0 = SpdFactor::of(&a, k).unwrap();
        let mut work = FactorWork::default();
        {
            let inf = f64::INFINITY;
            let mut f = f0.clone();
            assert!(!work.refactor_shifted(&mut f, &[0.0, inf, 0.0]));
            assert_eq!(f, f0);
            let mut full = vec![0.0; crate::ewcov::row_at(k)];
            full[crate::ewcov::row_at(1) + 1] = inf;
            assert!(!work.refactor_shifted_full(&mut f, &full));
            assert_eq!(f, f0);
        }
    }

    /// The fused rank-one update refuses a vector of the wrong length
    /// before it moves anything, and reports a pivot the rotation took
    /// beyond the doubles as no factor, though only the last column's has no
    /// entry below it for the check on entries to meet.
    #[test]
    fn the_fused_update_refuses_what_it_cannot_do() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.0];
        let f0 = SpdFactor::of(&a, 3).unwrap();
        for v in [vec![1.0, 2.0], vec![1.0, 2.0, 3.0, 4.0], vec![]] {
            let mut f = f0.clone();
            assert!(!f.add_outer_in_place_fused(&mut v.clone()), "{v:?}");
            assert_eq!(f, f0, "{v:?}: refused before moving");
        }
        let mut f = f0.clone();
        assert!(!f.add_outer_in_place_fused(&mut [1.0, f64::NAN, 0.0]));
        assert_eq!(f, f0);
        // One coordinate, a pivot of 1.7e308 and a row of the same: the new
        // pivot is beyond the doubles, with nothing below it.
        let big = f64::MAX;
        let huge = SpdFactor {
            l: Mat::from_fn(1, 1, |_, _| big),
            log_det: OnceLock::new(),
            attempts: 0,
            jitter: 0.0,
            moves: 0,
        };
        let mut f = huge.clone();
        assert!(!f.add_outer_in_place_fused(&mut [big]));
        let mut f = huge.clone();
        assert!(!f.add_outer_in_place(&mut [big]), "the unfused agrees");
        // And a sound update says so, as the unfused does.
        let mut f = f0.clone();
        let mut g = f0.clone();
        assert!(f.add_outer_in_place_fused(&mut [0.5, -1.0, 2.0]));
        assert!(g.add_outer_in_place(&mut [0.5, -1.0, 2.0]));
        assert_eq!(f, g);
    }

    /// [`SpdFactor::solve_into`] is [`SpdFactor::solve`] to the bit, in one
    /// kept matrix and one kept output across shapes it returns to, and the
    /// certificate formed in a dirty kept list is the one formed afresh.
    #[test]
    fn solving_into_kept_space_is_solving_to_the_bit() {
        let mut s = 17u64;
        let mut work = QuadWork::default();
        let mut out = vec![9.0; 3];
        let mut z = vec![f64::NAN; 40];
        for (k, m) in [
            (1, 1),
            (3, 1),
            (5, 2),
            (8, 3),
            (3, 1),
            (5, 2),
            (12, 1),
            (5, 2),
        ] {
            let a = spd(k, 10.0, &mut s);
            let f = SpdFactor::of(&a, k).unwrap();
            let b: Vec<f64> = (0..k * m).map(|_| draw(&mut s)).collect();
            f.solve_into(&b, k, m, &mut work, &mut out);
            let want = f.solve(&b, k, m);
            assert_eq!(
                out.iter().map(|v| v.canon_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.canon_bits()).collect::<Vec<_>>(),
                "order {k}, {m} columns"
            );
            assert_eq!(f.inverse_is_finite_in(&mut z), f.inverse_is_finite());
        }
        let hollow = SpdFactor::hollow();
        assert_eq!(hollow.order(), 0);
    }

    /// A solve of order `k` is kept a space up to `KEPT_ORDER`, past it
    /// none: the thread's buffers stay bounded. A space is found again by
    /// its shape, and a thread keeps at most sixteen shapes.
    #[test]
    fn the_kept_spaces_are_bounded_by_order_and_count() {
        let spd = |k: usize| -> Vec<f64> {
            (0..k * k)
                .map(|n| {
                    if n / k == n % k {
                        2.0 + (n / k) as f64
                    } else {
                        0.1
                    }
                })
                .collect()
        };
        let mut out = Vec::new();
        let mut solves = Solves::new();
        for (k, kept) in [(2, 1), (KEPT_ORDER, 2), (KEPT_ORDER + 1, 2)] {
            let (a, b) = (spd(k), vec![1.0; k]);
            let attempts = solve_in(&mut solves, &a, &b, k, 1, &mut out).unwrap();
            let (want, want_attempts) = crate::solve_spd(&a, &b, k, 1).unwrap();
            assert_eq!((attempts, &out), (want_attempts, &want), "order {k}");
            assert_eq!(solves.len(), kept, "spaces after order {k}");
        }

        let mut solves = Solves::new();
        let first = kept_work(&mut solves, 3, 1) as *const SolveWork;
        kept_work(&mut solves, 4, 2);
        kept_work(&mut solves, 5, 3);
        assert_eq!(solves.len(), 3);
        assert_eq!(kept_work(&mut solves, 3, 1) as *const SolveWork, first);
        assert_eq!(solves.len(), 3, "a shape found is not made again");
        let third = kept_work(&mut solves, 5, 3) as *const SolveWork;
        assert_eq!(third, &solves[2].2 as *const SolveWork);
        let second = kept_work(&mut solves, 4, 2) as *const SolveWork;
        assert_eq!(second, &solves[1].2 as *const SolveWork);
        assert_ne!(first, second);

        let mut solves = Solves::new();
        for k in 1..=16 {
            kept_work(&mut solves, k, 1);
        }
        assert_eq!(solves.len(), 16);
        kept_work(&mut solves, 17, 1);
        assert_eq!(solves.len(), 1, "the seventeenth shape clears the rest");
        assert_eq!((solves[0].0, solves[0].1), (17, 1));
    }

    #[test]
    fn dot_aug_matches_the_augmented_row() {
        let beta = [0.5, 2.0, -1.0];
        let x = [3.0, 4.0];
        let z = [1.0, 3.0, 4.0];
        let by_hand: f64 = z.iter().zip(&beta).map(|(z, b)| z * b).sum();
        assert_eq!(dot_aug(&beta, &x, true), by_hand);
        assert_eq!(dot_aug(&beta[1..], &x, false), 2.0 * 3.0 - 4.0);
    }

    #[test]
    fn dot_aug_multi_acc_holds_exact_oracle_and_threshold_sides() {
        let mut s = 666u64;
        let mut lcg = || -> f64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let serial = |beta: &[f64], x: &[f64], intercept: bool| -> f64 {
            let (mut acc, slopes) = if intercept {
                (beta[0], &beta[1..])
            } else {
                (0.0, beta)
            };
            for (&b, &xi) in slopes.iter().zip(x) {
                acc += xi * b;
            }
            acc
        };
        // The order the sum is defined by: slope `i` into accumulator
        // `i mod 4`, chunk by chunk, the tail after the intercept, then
        // `rem + ((s0 + s1) + (s2 + s3))`. The kernel takes eight slopes an
        // iteration for speed (PLAN 666 pa arm64) and must keep these bits.
        let four_lane = |beta: &[f64], x: &[f64], intercept: bool| -> f64 {
            let (acc0, slopes) = if intercept {
                (beta[0], &beta[1..])
            } else {
                (0.0, beta)
            };
            let full = slopes.len() / 4 * 4;
            let mut s = [0.0f64; 4];
            for i in 0..full {
                s[i % 4] += x[i] * slopes[i];
            }
            let mut rem = acc0;
            for i in full..slopes.len() {
                rem += x[i] * slopes[i];
            }
            rem + ((s[0] + s[1]) + (s[2] + s[3]))
        };
        for &intercept in &[false, true] {
            for k in [
                0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 20, 23, 24, 31, 32, 33,
                64, 100, 200, 256,
            ] {
                let beta: Vec<f64> = (0..k + usize::from(intercept))
                    .map(|_| lcg() * 3.0)
                    .collect();
                let x: Vec<f64> = (0..k).map(|_| lcg() * 2.0).collect();
                let got = dot_aug(&beta, &x, intercept);
                let ser = serial(&beta, &x, intercept);
                if k >= 4 {
                    assert_eq!(
                        got.to_bits(),
                        four_lane(&beta, &x, intercept).to_bits(),
                        "k={k} intercept={intercept} must keep the four-lane order"
                    );
                }
                if k < 4 {
                    assert_eq!(
                        got.to_bits(),
                        ser.to_bits(),
                        "k={k} intercept={intercept} must stay bit-identical below 4"
                    );
                }
                let exact = crate::oracle::exact::dot_aug(&beta, &x, intercept);
                let (b0, slopes) = if intercept {
                    (beta[0].abs(), &beta[1..])
                } else {
                    (0.0, beta.as_slice())
                };
                let cond: f64 = b0
                    + slopes
                        .iter()
                        .zip(&x)
                        .map(|(b, xi)| (b * xi).abs())
                        .sum::<f64>();
                let bound = ((k / 4 + 4) as f64) * f64::EPSILON * cond;
                assert!(
                    (got - exact).abs() <= bound,
                    "k={k} intercept={intercept}: |{got} - {exact}| = {} > {bound}",
                    (got - exact).abs()
                );
            }
            // NaN in every lane (0..4) and remainder propagates cleanly.
            for pos in 0..7 {
                let mut beta = vec![1.0; 7 + usize::from(intercept)];
                let x = vec![1.5; 7];
                beta[pos + usize::from(intercept)] = f64::NAN;
                assert!(dot_aug(&beta, &x, intercept).is_nan());
            }
        }
        // Large positive terms: 4 accumulators beat or match serial error vs exact oracle at k=200.
        let mut err_new = 0.0_f64;
        let mut err_ser = 0.0_f64;
        for _ in 0..200 {
            let beta: Vec<f64> = (0..201).map(|_| 0.5 + lcg().abs()).collect();
            let x: Vec<f64> = (0..200).map(|_| 0.5 + lcg().abs()).collect();
            let exact = crate::oracle::exact::dot_aug(&beta, &x, true);
            err_new += (dot_aug(&beta, &x, true) - exact).abs();
            err_ser += (serial(&beta, &x, true) - exact).abs();
        }
        assert!(
            err_new <= err_ser,
            "4-acc mean error ({err_new}) should not exceed serial ({err_ser}) on positive sums"
        );
    }

    /// `FactorWork::factor_ridged` of a packed triangle is `SpdFactor::of` of
    /// `C + ridge·I` laid out as a square ([`crate::LowerTriangle::ridged_
    /// lower_into`]), to the bit -- `L`, the attempts, the jitter, every
    /// zero above the diagonal -- written over a kept factor of its order, of
    /// another, or of none: definite matrices, singular ones that climb a
    /// jitter rung, an indefinite one every rung fails, negative zeros below
    /// the diagonal, a trace below zero and one of exactly zero, sides 0 to
    /// 20.
    #[test]
    fn factor_ridged_is_the_factor_of_the_ridged_square() {
        let mut s = 11u64;
        let mut lcg = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let bits = |f: &Option<SpdFactor>| {
            f.as_ref().map(|f| {
                let k = f.order();
                let l: Vec<u64> = (0..k * k).map(|p| f.l[(p / k, p % k)].to_bits()).collect();
                (l, f.attempts, f.jitter.to_bits(), f.moves)
            })
        };
        let mut work = FactorWork::default();
        let mut checked = 0;
        for k in 0..=20usize {
            let rows = k + 2;
            let x: Vec<f64> = (0..rows * k).map(|_| lcg()).collect();
            let gram =
                |i: usize, j: usize| (0..rows).map(|r| x[r * k + i] * x[r * k + j]).sum::<f64>();
            let full = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
                (0..k * k).map(|p| f(p / k, p % k)).collect()
            };
            let cases: Vec<(Vec<f64>, f64)> = vec![
                (full(&|i, j| gram(i, j)), 0.0),
                (full(&|i, j| gram(i, j)), 0.5),
                (full(&|i, j| x[i] * x[j]), 0.0),
                (
                    full(&|i, j| if i == j { -1.0 - i as f64 } else { -0.0 }),
                    0.0,
                ),
                (full(&|i, j| if i == j { 0.0 } else { -0.0 }), 1e-3),
                (full(&|i, j| if i == j { 0.0 } else { -0.0 }), 0.0),
                (full(&|i, j| if i == j { 1.0 } else { -0.0 }), 0.0),
                (full(&|i, j| gram(i, j) * 1e-300), 1e-310),
            ];
            for (c, ridge) in cases {
                let tri = crate::LowerTriangle::from(c);
                let mut square = Vec::new();
                tri.ridged_lower_into(&mut square, ridge);
                let want = SpdFactor::of(&square, k);
                // Written over a kept factor of this order, of another, and
                // over none.
                for spare_order in [k, k + 1, 0] {
                    let kept = SpdFactor::of(&vec![1.0; spare_order * spare_order], spare_order);
                    // A matrix of ones is singular past order 1, but a
                    // jitter rung factorizes it: a factor to keep, where
                    // the order is 0 or the ladder gives one.
                    if let Some(kept) = kept {
                        work.give(kept);
                    }
                    let got = work.factor_ridged(tri.packed(), ridge, k);
                    assert_eq!(bits(&got), bits(&want), "k = {k}, ridge {ridge}");
                    checked += usize::from(got.is_some());
                    if let Some(f) = got {
                        work.give(f);
                    }
                    work.drop_spares();
                }
            }
        }
        assert!(checked > 100, "{checked}");
    }

    /// `solve_spd_ridged` on a packed triangle is `solve_spd` on `C +
    /// ridge·I` laid out as a square ([`crate::LowerTriangle::ridged_lower_
    /// into`]), to the bit, attempts and all: definite matrices, ones a
    /// ridge of 0 leaves singular so a jitter rung is climbed, an
    /// indefinite one every rung fails, negative zeros below the diagonal
    /// (with a right-hand side of negative zeros, which shows their sign),
    /// a trace below zero and one of exactly zero, and sides 0 to 20.
    #[test]
    fn solve_spd_ridged_is_solve_spd_on_the_ridged_square() {
        let mut s = 7u64;
        let mut lcg = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for k in 0..=20usize {
            let rows = k + 2;
            let x: Vec<f64> = (0..rows * k).map(|_| lcg()).collect();
            let gram =
                |i: usize, j: usize| (0..rows).map(|r| x[r * k + i] * x[r * k + j]).sum::<f64>();
            let b: Vec<f64> = (0..k).map(|_| lcg()).collect();
            let mut cases: Vec<(Vec<f64>, f64)> = Vec::new();
            let full = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
                (0..k * k).map(|p| f(p / k, p % k)).collect()
            };
            cases.push((full(&|i, j| gram(i, j)), 0.0));
            cases.push((full(&|i, j| gram(i, j)), 0.5));
            // Rank one: singular at ridge 0 from k = 2.
            cases.push((full(&|i, j| x[i] * x[j]), 0.0));
            // Indefinite, a trace below zero, negative zeros off the diagonal.
            cases.push((
                full(&|i, j| if i == j { -1.0 - i as f64 } else { -0.0 }),
                0.0,
            ));
            cases.push((full(&|i, j| if i == j { 0.0 } else { -0.0 }), 1e-3));
            // A trace of exactly 0: the jitter's base is 1, not 0/k, so a
            // rung above the first rescues the zero matrix.
            cases.push((full(&|i, j| if i == j { 0.0 } else { -0.0 }), 0.0));
            // Negative zeros below a unit diagonal: each is read as +0, as
            // `solve_spd`'s square reads it, which a negative zero on the
            // right-hand side shows in the solution's signs.
            cases.push((full(&|i, j| if i == j { 1.0 } else { -0.0 }), 0.0));
            // The first entry 1, the rest negative zeros.
            let signed: Vec<f64> = (0..k).map(|i| if i == 0 { 1.0 } else { -0.0 }).collect();
            for (c, ridge) in cases {
                let zero = k > 0 && ridge == 0.0 && c.iter().all(|&v| v == 0.0);
                let tri = crate::LowerTriangle::from(c);
                let mut square = Vec::new();
                tri.ridged_lower_into(&mut square, ridge);
                for b in [&b, &signed] {
                    let want = solve_spd(&square, b, k, 1);
                    let got = solve_spd_ridged(tri.packed(), ridge, b, k);
                    let bits = |v: &Option<(Vec<f64>, u32)>| {
                        v.as_ref()
                            .map(|(x, a)| (x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), *a))
                    };
                    assert_eq!(bits(&got), bits(&want), "k = {k}, ridge {ridge}, b {b:?}");
                    if zero {
                        assert_eq!(got.as_ref().map(|g| g.1), Some(1), "k = {k}");
                    }
                }
            }
        }
    }

    /// `solve_spd` and `SpdFactor::of` climb one ladder (review 2026-09-12,
    /// D2): on a matrix that needs no jitter, a singular one and an
    /// indefinite one that every rung fails, both take the same number of
    /// attempts, and the solve is the kept factor's to the bit.
    #[test]
    fn solve_spd_and_the_kept_factor_climb_one_ladder() {
        let (k, b) = (2, [1.0, 2.0]);
        for (a, rungs) in [
            ([4.0, 1.0, 1.0, 3.0], Some(Some(0))),
            // Singular: which rung rescues it is faer's business; that the
            // two take the same one is the test.
            ([1.0, 1.0, 1.0, 1.0], None),
            // Indefinite: every rung fails.
            ([1.0, 2.0, 2.0, 1.0], Some(None)),
        ] {
            let solved = solve_spd(&a, &b, k, 1);
            let kept = SpdFactor::of(&a, k);
            let attempts = solved.as_ref().map(|s| s.1);
            assert_eq!(attempts, kept.as_ref().map(SpdFactor::attempts), "{a:?}");
            if let Some(want) = rungs {
                assert_eq!(attempts, want, "{a:?}");
            }
            if let (Some((x, _)), Some(f)) = (solved, kept) {
                // `bᵀA⁻¹b`, from the kept factor and from the solve.
                let q = f.quad_forms(&b, k, 1)[0];
                assert_eq!(q, (b[0] * x[0] + b[1] * x[1]).max(0.0), "{a:?}");
            }
        }
    }

    #[test]
    fn solves_well_conditioned() {
        // A = [[4,1],[1,3]], b = [1, 2] => x = [1/11, 7/11]
        let (x, jit) = solve_spd(&[4.0, 1.0, 1.0, 3.0], &[1.0, 2.0], 2, 1).unwrap();
        assert_eq!(jit, 0);
        assert!((x[0] - 1.0 / 11.0).abs() < 1e-14);
        assert!((x[1] - 7.0 / 11.0).abs() < 1e-14);
    }

    #[test]
    fn quad_forms_and_log_det_by_hand() {
        // A = [[4,1],[1,3]]: det = 11, A⁻¹ = [[3,-1],[-1,4]]/11.
        // d1 = [1,2]: d1ᵀA⁻¹d1 = (3 - 4 + 16)/11 = 15/11; d2 = [1,0]: 3/11.
        let a = [4.0, 1.0, 1.0, 3.0];
        let (q, ld, jit) = quad_forms_logdet(&a, &[1.0, 2.0, 1.0, 0.0], 2, 2).unwrap();
        assert_eq!(jit, 0);
        assert!((q[0] - 15.0 / 11.0).abs() < 1e-14);
        assert!((q[1] - 3.0 / 11.0).abs() < 1e-14);
        assert!((ld - 11f64.ln()).abs() < 1e-14);
        // The same solve, through solve_spd, gives the same quadratic form.
        let (x, _) = solve_spd(&a, &[1.0, 2.0], 2, 1).unwrap();
        assert!((q[0] - (x[0] + 2.0 * x[1])).abs() < 1e-14);
    }

    /// A factor fresh from [`SpdFactor::of`] -- never moved -- gives the
    /// one-shot numbers to the bit. A moved one does not: it holds the moved
    /// matrix to rounding, as `a_moved_factor_is_a_fresh_factorization_of_
    /// the_moved_matrix` measures (task 170).
    #[test]
    fn a_kept_factor_gives_the_one_shot_numbers_to_the_bit() {
        let k = 4;
        let mut state = 7u64;
        let mut lcg = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let g: Vec<f64> = (0..k * k).map(|_| lcg()).collect();
        // A = GᵀG + I: SPD by construction.
        let mut a = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                a[i * k + j] = (0..k).map(|r| g[r * k + i] * g[r * k + j]).sum::<f64>()
                    + if i == j { 1.0 } else { 0.0 };
            }
        }
        let f = SpdFactor::of(&a, k).unwrap();
        assert_eq!(f.moves(), 0, "a fresh factor");
        for _ in 0..5 {
            let d: Vec<f64> = (0..k * 2).map(|_| lcg()).collect();
            let (q, ld, jit) = quad_forms_logdet(&a, &d, k, 2).unwrap();
            assert_eq!(f.quad_forms(&d, k, 2), q);
            assert_eq!(f.log_det(), ld);
            assert_eq!(f.attempts(), jit);
        }
    }

    #[test]
    fn quad_forms_jitter_a_singular_matrix_and_never_go_negative() {
        let a = [1.0, 1.0, 1.0, 1.0];
        let (q, ld, jit) = quad_forms_logdet(&a, &[1.0, -1.0, 0.0, 0.0], 2, 2).unwrap();
        assert!(jit > 0);
        assert!(ld.is_finite());
        assert!(q.iter().all(|v| v.is_finite() && *v >= 0.0));
        // The zero vector has a zero form, exactly.
        assert_eq!(q[1], 0.0);
    }

    /// A quadratic form of a vector holding a NaN is NaN, under the kept
    /// factor (`quad_forms`, `quad_form`) and the one-shot path
    /// (`quad_forms_logdet`), and the other columns of the batch are their
    /// own forms to the bit. The clamp against rounding was `acc.max(0.0)`,
    /// and `f64::max` returns its other argument when one is NaN, so such a
    /// vector read as a form of 0: a row sitting on every mean, which
    /// `bocpd` learned until task 179 (task 181).
    #[test]
    fn a_quadratic_form_of_a_nan_is_nan() {
        let (a, k) = ([4.0, 1.0, 1.0, 3.0], 2);
        let f = SpdFactor::of(&a, k).unwrap();
        // A NaN in the first column and in the last, around `[1, 2]`, whose
        // form is 15/11 (`quad_forms_and_log_det_by_hand`).
        let d = [f64::NAN, 1.0, 1.0, 2.0, 1.0, f64::NAN];
        let alone = f.quad_forms(&[1.0, 2.0], k, 1)[0];
        assert!((alone - 15.0 / 11.0).abs() < 1e-14, "{alone}");
        let (once, log_det, _) = quad_forms_logdet(&a, &d, k, 3).unwrap();
        for q in [f.quad_forms(&d, k, 3), once] {
            assert!(q[0].is_nan() && q[2].is_nan(), "{q:?}");
            assert_eq!(q[1].to_bits(), alone.to_bits(), "{q:?}");
        }
        assert_eq!(log_det.to_bits(), f.log_det().to_bits());
        let mut work = QuadWork::default();
        for v in [[f64::NAN, 1.0], [1.0, f64::NAN], [f64::NAN, f64::NAN]] {
            let q = f.quad_form(&v, &mut work);
            assert!(q.is_nan(), "{v:?}: {q}");
        }
        // The kept column carries nothing of the NaN into the next form.
        assert_eq!(
            f.quad_form(&[1.0, 2.0], &mut work).to_bits(),
            alone.to_bits()
        );
    }

    /// A form that rounding takes below zero is still lifted to 0, by the
    /// kept factor's forms and by its one-column form alike. A factor
    /// needs a pivot far below its column's scale for that -- here `2⁻⁵⁸`
    /// under unit pivots, which a state may hold (`SpdFactorState`) -- and a
    /// vector that pivot's row nearly cancels: the form's terms reach
    /// `7e14` and their sum rounds to `-0.125`. In some 800,000 random
    /// tries -- near-singular matrices of order 2 and 3 conditioned up to
    /// `1e16`, and unit factors moved by a decay down to `2⁻¹¹⁰` and a row
    /// -- no factorization or move made one: the clamp is a guarantee, not
    /// a path a stream takes often.
    #[test]
    fn a_form_rounding_takes_below_zero_is_lifted_to_zero() {
        let (a, b, l) = (-0.2209010847544407, 0.004177471509723141, 2f64.powi(-58));
        let f = SpdFactor::try_from(SpdFactorState {
            order: 3,
            lower: vec![1.0, 0.0, a, 1.0, b, l],
            attempts: 0,
            jitter: 0.0,
            moves: 0,
        })
        .unwrap();
        let d = [
            -0.0674612348766509,
            0.07253625718759793,
            0.015205278110949433,
        ];
        assert_eq!(d[2], a * d[0] + b * d[1], "the row the pivot cancels");
        // The form as the solves leave it, summed in `quad_forms`' order.
        let x = f.solve(&d, 3, 1);
        let raw = d[0] * x[0] + d[1] * x[1] + d[2] * x[2];
        assert_eq!(raw, -0.125, "{x:?}");
        assert_eq!(f.quad_forms(&d, 3, 1)[0].to_bits(), 0f64.to_bits());
        let mut work = QuadWork::default();
        assert_eq!(f.quad_form(&d, &mut work).to_bits(), 0f64.to_bits());
        // The clamp itself: every negative to `+0.0`, the smallest
        // subnormal, `−∞` and `-0.0` among them; a number at or above zero,
        // and an infinity, as it is, which is `max(0.0)`'s answer to the bit;
        // and a NaN kept, where `max(0.0)` answered 0.
        for v in [-f64::from_bits(1), -1e-300, -0.125, f64::NEG_INFINITY, -0.0] {
            assert_eq!(clamp_rounding(v).to_bits(), 0f64.to_bits(), "{v:e}");
        }
        for v in [0.0, f64::from_bits(1), 15.0 / 11.0, 1e300, f64::INFINITY] {
            assert_eq!(clamp_rounding(v).to_bits(), v.to_bits(), "{v:e}");
            assert_eq!(clamp_rounding(v).to_bits(), v.max(0.0).to_bits(), "{v:e}");
        }
        assert!(clamp_rounding(f64::NAN).is_nan());
        assert_eq!(f64::NAN.max(0.0), 0.0, "the clamp this replaced");
    }

    /// A factor state of an order whose triangle no `usize` holds is
    /// refused by name. `k.checked_mul(k + 1)` formed `k + 1` first, so at
    /// `usize::MAX` the addition overflowed: a panic in a debug build, and
    /// in a release one a wrap to a triangle of 0 that an empty `lower`
    /// matched, and `Mat::zeros` then aborted on the capacity (review
    /// 2026-10-06, CA3). A `quantile` state carries this form.
    #[test]
    fn a_factor_state_of_an_impossible_order_is_refused() {
        for order in [usize::MAX, usize::MAX - 1] {
            let refused = SpdFactor::try_from(SpdFactorState {
                order,
                lower: Vec::new(),
                attempts: 0,
                jitter: 0.0,
                moves: 0,
            })
            .err()
            .unwrap_or_else(|| panic!("order {order}: read"));
            assert!(
                refused.contains("the wrong number for its size"),
                "{order}: {refused}"
            );
        }
    }

    #[test]
    fn jitters_singular_matrix() {
        // Rank-1 matrix: plain llt fails, jitter recovers something finite.
        let a = [1.0, 1.0, 1.0, 1.0];
        let (x, jit) = solve_spd(&a, &[1.0, 1.0], 2, 1).unwrap();
        assert!(jit > 0);
        assert!(x.iter().all(|v| v.is_finite()));
    }

    /// `inverse_is_finite` is sound: over matrices at every scale from the
    /// subnormal to near overflow, well and badly conditioned, whenever it
    /// says so the diagonal of `A⁻¹` is finite; and diagonals that are not
    /// finite are among them, for it to catch (docs/PLAN.md task 140).
    #[test]
    fn inverse_is_finite_never_passes_a_diagonal_that_is_not() {
        let mut s = 1u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let (mut certified, mut not_finite) = (0, 0);
        for exp in [
            -320, -312, -310, -309, -308, -305, -300, -200, -100, 0, 100, 150, 154,
        ] {
            let scale: f64 = format!("1e{exp}").parse().unwrap();
            for k in 1..=6 {
                for shift in [0.0, 1e-8, 1.0] {
                    for _ in 0..20 {
                        // `scale · (B Bᵀ + shift · I)`.
                        let b: Vec<f64> = (0..k * k).map(|_| next()).collect();
                        let mut a = vec![0.0; k * k];
                        for i in 0..k {
                            for j in 0..k {
                                let v: f64 = (0..k).map(|l| b[i * k + l] * b[j * k + l]).sum();
                                a[i * k + j] = scale * (v + if i == j { shift } else { 0.0 });
                            }
                        }
                        let Some(f) = SpdFactor::of(&a, k) else {
                            continue;
                        };
                        let finite = f.inverse_diagonal(k).iter().all(|v| v.is_finite());
                        if f.inverse_is_finite() {
                            certified += 1;
                            assert!(finite, "scale 1e{exp}, k {k}: {a:?}");
                        }
                        not_finite += usize::from(!finite);
                    }
                }
            }
        }
        assert!(
            certified > 0 && not_finite > 0,
            "{certified} certified, {not_finite} not finite: both must occur"
        );
    }

    /// The jitter is `eps · trace/k` (`trace/k` = 2.5 here, a singular
    /// matrix whose first row sums to 6), and 1 stands in for `trace/k`
    /// when the trace is not positive: the zero matrix is rescued at the
    /// first rung with exactly `1e-12`, a negative definite one fails every
    /// rung (task 158).
    #[test]
    fn the_jitter_is_a_rung_times_trace_over_k() {
        let a = [4.0, 2.0, 2.0, 1.0];
        let f = SpdFactor::of(&a, 2).unwrap();
        assert!(f.attempts() > 0, "the singular matrix needed a rung");
        let eps = [0.0, 1e-12, 1e-9, 1e-6, 1e-3][f.attempts() as usize];
        assert_eq!(f.jitter(), 2.5 * eps);
        // The 3x3 trace is 9, `trace/k` 3.
        let b = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 7.0];
        let g = SpdFactor::of(&b, 3).unwrap();
        let eps = [0.0, 1e-12, 1e-9, 1e-6, 1e-3][g.attempts() as usize];
        assert!(g.attempts() > 0);
        assert_eq!(g.jitter(), 3.0 * eps);
        let zero = SpdFactor::of(&[0.0; 4], 2).expect("a zero Gram is rescued");
        assert_eq!((zero.attempts(), zero.jitter()), (1, 1e-12));
        assert!(SpdFactor::of(&[-1.0, 0.0, 0.0, -1.0], 2).is_none());
    }

    /// `inverse_is_finite`'s certificate from its definition, by faer
    /// rather than the hand-written substitution: `z = M(L)⁻¹ 1` with
    /// `M(L)` the comparison matrix (`|l_jj|` on the diagonal, `−|l_ij|`
    /// below it), `b = max(max z, 1)`, `l = max(max |l_ij|, 1)`, and the
    /// quantity `k² · l · b²` it holds to `1e300`.
    fn certificate(f: &SpdFactor) -> f64 {
        let l = f.l.as_ref();
        let k = l.nrows();
        let m = Mat::from_fn(k, k, |i, j| match i.cmp(&j) {
            std::cmp::Ordering::Equal => l[(i, i)].abs(),
            std::cmp::Ordering::Greater => -l[(i, j)].abs(),
            std::cmp::Ordering::Less => 0.0,
        });
        let mut z = Mat::from_fn(k, 1, |_, _| 1.0);
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(
            m.as_ref(),
            z.as_mut(),
            Par::Seq,
        );
        let b = (0..k).fold(1.0f64, |a, i| a.max(z[(i, 0)]));
        let mut lmax = 1.0f64;
        for i in 0..k {
            for j in 0..=i {
                lmax = lmax.max(l[(i, j)].abs());
            }
        }
        (k * k) as f64 * lmax * b * b
    }

    /// Matrices built to land the certificate a few per cent either side of
    /// its `1e300` limit, so every term of it decides one of them: `k` from
    /// 1 to 4, rows coupled strongly (so `z` is mostly the substitution's
    /// sums), and a first row at `1e6` so `l > 1`. `inverse_is_finite` is
    /// the faer-computed certificate's verdict on each (task 158).
    #[test]
    fn inverse_is_finite_is_its_certificate_on_either_side_of_the_limit() {
        // `L0`, lower triangular with strong, uneven coupling below the diagonal.
        let l0 = |i: usize, j: usize| -> f64 {
            match i.cmp(&j) {
                std::cmp::Ordering::Equal => 1.0 + 0.25 * i as f64,
                std::cmp::Ordering::Greater => -(1.5 + 0.5 * (i + 2 * j) as f64),
                std::cmp::Ordering::Less => 0.0,
            }
        };
        // `A = (D L0)(D L0)ᵀ`, `D = diag(√s, ..., √s)` with its first entry
        // `top` instead when that is past 1; the factor is `D L0` up to
        // rounding.
        let build = |k: usize, top: f64, s: f64| -> Vec<f64> {
            let d = |i: usize| if i == 0 && top > 1.0 { top } else { s.sqrt() };
            let lt = |i: usize, j: usize| d(i) * l0(i, j);
            let mut a = vec![0.0; k * k];
            for i in 0..k {
                for j in 0..k {
                    a[i * k + j] = (0..k).map(|r| lt(i, r) * lt(j, r)).sum();
                }
            }
            a
        };
        let (mut certified, mut refused) = (0, 0);
        for k in 1..=4usize {
            for top in [1.0, 1e6] {
                if k == 1 && top > 1.0 {
                    continue;
                }
                let s0 = 1e-280;
                let q0 = certificate(&SpdFactor::of(&build(k, top, s0), k).unwrap());
                for r in [0.5, 0.95, 1.05, 2.0] {
                    // The certificate goes as `1/s` once `z` is past 1.
                    let s = s0 * q0 / (r * 1e300);
                    let f = SpdFactor::of(&build(k, top, s), k).unwrap();
                    assert_eq!(f.attempts(), 0, "k {k}, top {top}, r {r}");
                    let q = certificate(&f);
                    let ratio = q / 1e300;
                    assert!(
                        (ratio - r).abs() < 0.01 * r,
                        "k {k}, top {top}: certificate {q:e} for target {r}"
                    );
                    assert_eq!(f.inverse_is_finite(), q <= 1e300, "k {k}, top {top}, r {r}");
                    if top > 1.0 {
                        assert!(f.l[(0, 0)] > 1e5, "l > 1 on this case");
                    }
                    certified += usize::from(q <= 1e300);
                    refused += usize::from(q > 1e300);
                }
            }
        }
        assert_eq!((certified, refused), (14, 14));
    }

    /// `z_0 = 1/l_00` exactly at the substitution's `1e150` cut is not
    /// refused there: `1e150²` rounds to just under `1e300`, so the 1x1
    /// matrix `[1e-300]`, whose inverse is `1e300`, is certified (task 158).
    #[test]
    fn a_pivot_exactly_at_the_cut_is_certified() {
        let f = SpdFactor::of(&[1e-300], 1).unwrap();
        assert_eq!(1.0 / f.l[(0, 0)], 1e150, "z_0 lands on the cut");
        assert!(certificate(&f) <= 1e300);
        assert!(f.inverse_is_finite());
        let inv = f.inverse_diagonal(1)[0];
        assert!((inv / 1e300 - 1.0).abs() < 1e-15, "{inv:e}");
    }

    // ---- task 170: the moves, against faer ------------------------------

    /// A uniform draw in `[-1, 1)` from a seeded LCG, the suite's generator.
    fn draw(s: &mut u64) -> f64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// `A = Q diag(λ) Qᵀ`, row-major, with `Q` the orthogonal factor of a
    /// random matrix (faer's QR) and `λ` geometric from 1 to `cond`, exactly
    /// symmetric: a positive definite matrix of condition number `cond`.
    fn spd(k: usize, cond: f64, s: &mut u64) -> Vec<f64> {
        let g = Mat::from_fn(k, k, |_, _| draw(s));
        let q = g.qr().compute_Q();
        let lam = |i: usize| {
            if k == 1 {
                1.0
            } else {
                cond.powf(i as f64 / (k - 1) as f64)
            }
        };
        let mut a = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                a[i * k + j] = (0..k).map(|r| q[(i, r)] * lam(r) * q[(j, r)]).sum();
            }
        }
        for i in 0..k {
            for j in 0..i {
                let v = 0.5 * (a[i * k + j] + a[j * k + i]);
                a[i * k + j] = v;
                a[j * k + i] = v;
            }
        }
        a
    }

    /// faer's own factor of `A` (row-major), from scratch: the oracle.
    fn faer_factor(a: &[f64], k: usize) -> Mat<f64> {
        Mat::from_fn(k, k, |i, j| a[i * k + j])
            .llt(faer::Side::Lower)
            .expect("the oracle factorizes")
            .L()
            .to_owned()
    }

    /// `‖X‖_F` of a row-major matrix.
    fn frob(a: &[f64]) -> f64 {
        a.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    /// `‖L Lᵀ − A‖_F`, the product by faer.
    fn residual(l: MatRef<'_, f64>, a: &[f64]) -> f64 {
        let k = l.nrows();
        let llt = l * l.transpose();
        let d: Vec<f64> = (0..k * k).map(|ij| llt[(ij / k, ij % k)] - a[ij]).collect();
        frob(&d)
    }

    /// `κ₂(A)` from faer's eigenvalues.
    fn kappa(a: &[f64], k: usize) -> f64 {
        let ev = Mat::from_fn(k, k, |i, j| a[i * k + j])
            .self_adjoint_eigenvalues(faer::Side::Lower)
            .unwrap();
        ev[k - 1] / ev[0]
    }

    /// `uᵀA⁻¹u` and `ln det A` by faer from scratch: the oracle's numbers.
    fn faer_quad_and_log_det(a: &[f64], k: usize, u: &[f64]) -> (f64, f64) {
        let llt = Mat::from_fn(k, k, |i, j| a[i * k + j])
            .llt(faer::Side::Lower)
            .expect("the oracle factorizes");
        let x = llt.solve(Mat::from_fn(k, 1, |i, _| u[i]));
        let q = (0..k).map(|i| u[i] * x[(i, 0)]).sum();
        let l = llt.L();
        (q, 2.0 * (0..k).map(|i| l[(i, i)].ln()).sum::<f64>())
    }

    /// `c·A + v vᵀ`, row-major: the matrix an update moves to.
    fn stepped(a: &[f64], k: usize, c: f64, v: &[f64]) -> Vec<f64> {
        (0..k * k)
            .map(|ij| c * a[ij] + v[ij / k] * v[ij % k])
            .collect()
    }

    /// `E·A·E` with `E = diag(e)`, row-major: the matrix a congruence moves to.
    fn rescaled(a: &[f64], k: usize, e: &[f64]) -> Vec<f64> {
        (0..k * k).map(|ij| e[ij / k] * a[ij] * e[ij % k]).collect()
    }

    /// The factor is `faer`'s own `Mat::llt(Side::Lower)` to the bit, held as
    /// a matrix of its own so that it can be moved, and its solve is faer's
    /// `Llt::solve` to the bit (task 170): over matrices conditioned from 1
    /// to `1e12`, and over a singular one, whose rung the factor took is
    /// faer's factor of the matrix with that jitter on its diagonal.
    #[test]
    fn the_factor_is_faers_own_to_the_bit() {
        let mut s = 3u64;
        let mut cases: Vec<(Vec<f64>, usize)> = Vec::new();
        for cond in [1.0, 1e4, 1e8, 1e12] {
            for k in [1usize, 2, 5, 10, 17] {
                cases.push((spd(k, cond, &mut s), k));
            }
        }
        cases.push((vec![4.0, 2.0, 2.0, 1.0], 2));
        for (a, k) in cases {
            let f = SpdFactor::of(&a, k).unwrap();
            let jittered: Vec<f64> = (0..k * k)
                .map(|ij| a[ij] + if ij / k == ij % k { f.jitter() } else { 0.0 })
                .collect();
            let llt = Mat::from_fn(k, k, |i, j| jittered[i * k + j])
                .llt(faer::Side::Lower)
                .unwrap();
            for i in 0..k {
                for j in 0..k {
                    assert_eq!(f.l[(i, j)].to_bits(), llt.L()[(i, j)].to_bits(), "k {k}");
                }
            }
            let b: Vec<f64> = (0..2 * k).map(|_| draw(&mut s)).collect();
            let want = llt.solve(Mat::from_fn(k, 2, |i, j| b[j * k + i]));
            let got = f.solve(&b, k, 2);
            for j in 0..2 {
                for i in 0..k {
                    assert_eq!(got[j * k + i].to_bits(), want[(i, j)].to_bits(), "k {k}");
                }
            }
        }
    }

    /// A factor moved by [`SpdFactor::updated`] or [`SpdFactor::congruent`]
    /// is a factorization of the moved matrix, held to faer's factorization
    /// of that matrix from scratch, the oracle (task 170). Over matrices
    /// conditioned from 1 to `1e12`, `k` from 1 to 10, scales `c` from
    /// `1e-3` to 1 and steps at the matrix's own scale, and rescalings
    /// spread over up to six orders of magnitude (as far as keeps the
    /// rescaled matrix's condition under `1e13`), each move's reconstruction is
    /// within `8 ε` of the matrix's size (measured: 2.6), its factor within
    /// `4 ε κ` of faer's (1.2), the quadratic form it serves within `8 ε κ`
    /// (3.4) and `ln det` within `8 k ε κ`: the bounds a backward stable
    /// factorization of the moved matrix meets, which a fresh one meets at
    /// 1.9, 1 and 1. `ln det` is read before the move, so it is taken again
    /// after it.
    #[test]
    fn a_moved_factor_is_a_fresh_factorization_of_the_moved_matrix() {
        let eps = f64::EPSILON;
        let mut s = 11u64;
        let (mut updates, mut congruences) = (0, 0);
        for cond in [1.0, 1e4, 1e8, 1e12] {
            for k in [1usize, 2, 5, 10] {
                for trial in 0..12 {
                    let a = spd(k, cond, &mut s);
                    let f = SpdFactor::of(&a, k).unwrap();
                    assert_eq!(f.attempts(), 0, "cond {cond:e}, k {k}");
                    let _ = f.log_det();
                    let (moved, matrix) = if trial % 3 < 2 {
                        let c = match trial {
                            0 => 1.0,
                            1 => 1e-3,
                            _ => 0.5 * (draw(&mut s) + 1.0) + 1e-3,
                        };
                        let scale = frob(&a).sqrt() / (k as f64).sqrt();
                        let v: Vec<f64> = (0..k).map(|_| scale * draw(&mut s)).collect();
                        let mut work = v.clone();
                        updates += 1;
                        (f.updated(c, &mut work).unwrap(), stepped(&a, k, c, &v))
                    } else {
                        // `κ(E·A·E)` is up to `κ(A)` times the square of the
                        // spread of `e`: kept under `1e13`, which `f64` holds.
                        let spread = ((13.0 - cond.log10()) / 4.0).min(3.0);
                        let e: Vec<f64> =
                            (0..k).map(|_| 10f64.powf(spread * draw(&mut s))).collect();
                        congruences += 1;
                        (f.congruent(&e).unwrap(), rescaled(&a, k, &e))
                    };
                    let case = format!("cond {cond:e}, k {k}, trial {trial}");
                    assert_eq!(moved.moves(), 1, "{case}");
                    let size = frob(&matrix);
                    let back = residual(moved.l.as_ref(), &matrix);
                    assert!(
                        back <= 8.0 * eps * size,
                        "{case}: {:.2} eps",
                        back / (eps * size)
                    );
                    let kap = kappa(&matrix, k);
                    let lf = faer_factor(&matrix, k);
                    let dl: Vec<f64> = (0..k * k)
                        .map(|ij| moved.l[(ij / k, ij % k)] - lf[(ij / k, ij % k)])
                        .collect();
                    let lf_size: Vec<f64> = (0..k * k).map(|ij| lf[(ij / k, ij % k)]).collect();
                    assert!(
                        frob(&dl) <= 4.0 * eps * kap * frob(&lf_size),
                        "{case}: factor off by {:.2} eps kappa",
                        frob(&dl) / (eps * kap * frob(&lf_size))
                    );
                    let u: Vec<f64> = (0..k).map(|_| draw(&mut s)).collect();
                    let (q, ld) = faer_quad_and_log_det(&matrix, k, &u);
                    let got = moved.quad_forms(&u, k, 1)[0];
                    assert!(
                        (got - q).abs() <= 8.0 * eps * kap * q,
                        "{case}: quadratic form {got:e} against {q:e}"
                    );
                    assert!(
                        (moved.log_det() - ld).abs()
                            <= 8.0 * k as f64 * eps * kap * (1.0 + ld.abs()),
                        "{case}: ln det {} against {ld}",
                        moved.log_det()
                    );
                }
            }
        }
        assert!(
            updates > 100 && congruences > 50,
            "{updates} updates, {congruences} congruences"
        );
    }

    /// A factor moved to its cap, [`SpdFactor::MAX_MOVES`], still holds its matrix,
    /// and moves no more: the next update or congruence is refused, and its
    /// owner factorizes afresh (task 170). Pairs of moves as `robust`'s
    /// standardized band rows make them -- a mean-form update `c = W/(W+1)`
    /// with or without decay, then a rescaling by up to 5% -- over matrices
    /// conditioned from 1 to `1e12`: the reconstruction stays within `64 ε`
    /// of the matrix's size, the matrix itself tracked by the same
    /// recursion in `f64` (measured: 17 ε at up to 127 moves, 35 ε at up to
    /// 511, against a fresh factorization's 2 ε; the error grows about as
    /// the square root of the moves).
    #[test]
    fn a_factor_moved_to_its_cap_still_holds_its_matrix_and_moves_no_more() {
        let eps = f64::EPSILON;
        let mut s = 29u64;
        for cond in [1.0, 1e4, 1e8, 1e12] {
            for k in [2usize, 10] {
                for decay in [0.999, 1.0] {
                    let case = format!("cond {cond:e}, k {k}, decay {decay}");
                    let mut a = spd(k, cond, &mut s);
                    let mut f = SpdFactor::of(&a, k).unwrap();
                    assert!(f.can_move() && f.moves() == 0, "{case}");
                    let mut w_sum = 100.0f64;
                    while f.moves() < SpdFactor::MAX_MOVES {
                        let c = decay * w_sum / (decay * w_sum + 1.0);
                        w_sum = decay * w_sum + 1.0;
                        let scale = frob(&a).sqrt() / (k as f64).sqrt();
                        let v: Vec<f64> = (0..k)
                            .map(|_| (c / w_sum).sqrt() * scale * draw(&mut s))
                            .collect();
                        a = stepped(&a, k, c, &v);
                        let mut work = v.clone();
                        f = f.updated(c, &mut work).unwrap();
                        let e: Vec<f64> = (0..k).map(|_| 1.0 + 0.05 * draw(&mut s)).collect();
                        a = rescaled(&a, k, &e);
                        f = f.congruent(&e).unwrap();
                    }
                    assert_eq!(f.moves(), SpdFactor::MAX_MOVES, "{case}");
                    let back = residual(f.l.as_ref(), &a);
                    assert!(
                        back <= 64.0 * eps * frob(&a),
                        "{case}: {:.1} eps after {} moves",
                        back / (eps * frob(&a)),
                        SpdFactor::MAX_MOVES
                    );
                    assert!(!f.can_move(), "{case}");
                    let mut v = vec![0.1; k];
                    assert!(f.clone().updated(0.9, &mut v).is_none(), "{case}");
                    assert!(f.congruent(&vec![1.0; k]).is_none(), "{case}");
                }
            }
        }
    }

    /// `quad_form` is `quad_forms`' single form to the bit, its column kept
    /// in one working space across factors of every order, the order
    /// changing up and down between calls, a jittered factor among them
    /// (task 170).
    #[test]
    fn one_quadratic_form_in_a_kept_column_is_quad_forms_to_the_bit() {
        let mut s = 41u64;
        let mut work = QuadWork::default();
        let mut cases: Vec<(Vec<f64>, usize)> = Vec::new();
        for k in [1usize, 2, 5, 10, 17, 5, 1, 10] {
            for cond in [1.0, 1e6, 1e12] {
                cases.push((spd(k, cond, &mut s), k));
            }
        }
        cases.push((vec![4.0, 2.0, 2.0, 1.0], 2));
        for (a, k) in cases {
            let f = SpdFactor::of(&a, k).unwrap();
            for _ in 0..4 {
                let d: Vec<f64> = (0..k).map(|_| draw(&mut s)).collect();
                let want = f.quad_forms(&d, k, 1)[0];
                assert_eq!(
                    f.quad_form(&d, &mut work).to_bits(),
                    want.to_bits(),
                    "k {k}"
                );
            }
        }
        // The zero vector's form is exactly 0, as `quad_forms` gives it.
        let f = SpdFactor::of(&[4.0, 1.0, 1.0, 3.0], 2).unwrap();
        assert_eq!(f.quad_form(&[0.0, 0.0], &mut work), 0.0);
    }

    /// `quad_forms_into` is `quad_forms` to the bit, its matrix kept in one
    /// working space across factors of every order and every count of
    /// vectors, the shape changing up and down between calls, a NaN
    /// vector's form NaN, as there (task 316).
    #[test]
    fn quadratic_forms_in_a_kept_matrix_are_quad_forms_to_the_bit() {
        let mut s = 43u64;
        let mut work = QuadWork::default();
        let mut out = Vec::new();
        for (k, m) in [
            (1usize, 1usize),
            (4, 2),
            (4, 3),
            (10, 2),
            (17, 5),
            (4, 2),
            (2, 1),
        ] {
            for cond in [1.0, 1e6, 1e12] {
                let f = SpdFactor::of(&spd(k, cond, &mut s), k).unwrap();
                let mut d: Vec<f64> = (0..k * m).map(|_| draw(&mut s)).collect();
                if cond == 1e12 {
                    d[k * m - 1] = f64::NAN;
                }
                let want = f.quad_forms(&d, k, m);
                f.quad_forms_into(&d, k, m, &mut work, &mut out);
                let bits = |v: &[f64]| v.iter().map(|q| q.canon_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&out), bits(&want), "k {k}, m {m}, cond {cond}");
            }
        }
    }

    /// A factor read back from its state form is itself (task 170): fresh,
    /// moved and jittered, through msgpack named and compact and through
    /// JSON, it is equal, holds the same entries, rung and moves, and solves
    /// to the bit what the saved one solves. Two factors that differ in any
    /// one of entry, rung, shift or moves are not equal.
    #[test]
    fn a_factor_reads_back_from_its_state_as_itself() {
        let mut s = 43u64;
        let a = spd(5, 1e6, &mut s);
        let fresh = SpdFactor::of(&a, 5).unwrap();
        let mut v: Vec<f64> = (0..5).map(|_| draw(&mut s)).collect();
        let moved = fresh
            .clone()
            .updated(0.9, &mut v)
            .unwrap()
            .congruent(&[1.1, 0.9, 1.0, 1.05, 0.95])
            .unwrap();
        let jittered = SpdFactor::of(&[4.0, 2.0, 2.0, 1.0], 2).unwrap();
        assert!(moved.moves() == 2 && jittered.attempts() > 0);
        for f in [&fresh, &moved, &jittered] {
            let k = f.order();
            let named: SpdFactor =
                rmp_serde::from_slice(&rmp_serde::to_vec_named(f).unwrap()).unwrap();
            let compact: SpdFactor = rmp_serde::from_slice(&rmp_serde::to_vec(f).unwrap()).unwrap();
            let json: SpdFactor = serde_json::from_str(&serde_json::to_string(f).unwrap()).unwrap();
            for back in [named, compact, json] {
                assert_eq!(&back, f);
                assert_eq!(
                    (back.attempts(), back.jitter(), back.moves()),
                    (f.attempts(), f.jitter(), f.moves())
                );
                for j in 0..k {
                    for i in 0..k {
                        assert_eq!(back.l[(i, j)].to_bits(), f.l[(i, j)].to_bits());
                    }
                }
                let d: Vec<f64> = (0..2 * k).map(|_| draw(&mut s)).collect();
                let bits = |q: Vec<f64>| q.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(back.quad_forms(&d, k, 2)),
                    bits(f.quad_forms(&d, k, 2))
                );
                assert_eq!(bits(back.solve(&d, k, 2)), bits(f.solve(&d, k, 2)));
            }
        }
        // Each field on its own makes two factors different.
        let state = |f: &SpdFactor| SpdFactorState::from(f.clone());
        let read = |st: SpdFactorState| SpdFactor::try_from(st).unwrap();
        assert_ne!(fresh, moved);
        let mut entry = state(&moved);
        entry.lower[3] = f64::from_bits(entry.lower[3].to_bits() + 1);
        assert_ne!(read(entry), moved);
        let mut moves = state(&moved);
        moves.moves = 1;
        assert_ne!(read(moves), moved);
        let mut shift = state(&jittered);
        shift.jitter *= 2.0;
        assert_ne!(read(shift), jittered);
        let mut rung = state(&jittered);
        rung.attempts += 1;
        assert_ne!(read(rung), jittered);
    }

    /// A factor that needed jitter holds `A + δI`, which no move of `A`
    /// keeps: it is never moved (task 170).
    #[test]
    fn a_factor_that_needed_jitter_is_never_moved() {
        let a = [1.0, 1.0, 1.0, 1.0];
        let f = SpdFactor::of(&a, 2).unwrap();
        assert!(f.attempts() > 0 && !f.can_move());
        assert!(f.clone().updated(0.5, &mut [1.0, -1.0]).is_none());
        assert!(f.congruent(&[2.0, 0.5]).is_none());
    }

    /// A move that leaves a pivot of 0, or an entry that is not finite,
    /// spends the factor: `L Lᵀ` would not be positive definite, or not a
    /// number (task 170). A rescaling by `1e-300` takes a pivot of `1e-30`
    /// to 0 where one by `1e-200` keeps it; one by `1e300` takes an entry of
    /// `1e10` past the largest double where one by `1e290` does not; and an
    /// update whose pivot, `1e154` scaled by `√c` to `1.3e308`, meets a step
    /// of `1.3e308` rotates to `r = 1.84e308`, past it.
    #[test]
    fn a_move_that_leaves_a_zero_pivot_or_an_overflow_spends_the_factor() {
        let small = SpdFactor::of(&[1e-60, 0.0, 0.0, 1.0], 2).unwrap();
        assert_eq!(small.l[(0, 0)], 1e-30);
        assert!(small.clone().congruent(&[1e-300, 1.0]).is_none());
        assert!(small.congruent(&[1e-200, 1.0]).is_some());
        let big = SpdFactor::of(&[1e20, 0.0, 0.0, 1.0], 2).unwrap();
        assert!(big.clone().congruent(&[1e300, 1.0]).is_none());
        assert!(big.congruent(&[1e290, 1.0]).is_some());
        let huge = SpdFactor::of(&[1e308, 0.0, 0.0, 1.0], 2).unwrap();
        assert_eq!(huge.l[(0, 0)], 1e154);
        assert!(
            huge.clone()
                .updated(1.69e308, &mut [1.3e308, 0.0])
                .is_none()
        );
        assert!(huge.updated(1.69e308, &mut [1e307, 0.0]).is_some());
    }

    /// Each argument a move cannot take is refused on its own: a scale that
    /// is not a positive number, a step of the wrong size or with an entry
    /// that is not finite, a rescaling of the wrong size or with an entry
    /// that is not a positive finite number. Beside each, the same move with
    /// good arguments is taken.
    #[test]
    fn a_move_with_an_argument_it_cannot_take_is_refused() {
        let a = [4.0, 1.0, 1.0, 3.0];
        let f = SpdFactor::of(&a, 2).unwrap();
        assert!(f.clone().updated(0.5, &mut [1.0, -1.0]).is_some());
        for c in [0.0, -0.5, f64::NAN, f64::INFINITY] {
            assert!(f.clone().updated(c, &mut [1.0, -1.0]).is_none(), "c {c}");
        }
        for v in [
            vec![1.0],
            vec![1.0, 2.0, 3.0],
            vec![f64::NAN, 1.0],
            vec![1.0, f64::INFINITY],
        ] {
            assert!(f.clone().updated(0.5, &mut v.clone()).is_none(), "{v:?}");
        }
        assert!(f.clone().congruent(&[2.0, 0.5]).is_some());
        for e in [
            vec![2.0],
            vec![2.0, 0.5, 1.0],
            vec![0.0, 1.0],
            vec![1.0, -1.0],
            vec![f64::NAN, 1.0],
            vec![1.0, f64::INFINITY],
        ] {
            assert!(f.clone().congruent(&e).is_none(), "{e:?}");
        }
    }

    /// A scale of 0, of either sign, is refused at every order, as
    /// `updated`'s `c > 0` says. At order 1 nothing else would refuse it:
    /// `0·A + v vᵀ` is `v²`, a positive number, and the rotation would hand
    /// back its factor `|v|` as a move of a matrix that has kept none of its
    /// weight. At order 2 and up the rank-one `v vᵀ` leaves a pivot of
    /// `0/0`, which spends the factor anyway.
    #[test]
    fn a_scale_of_zero_is_refused_at_order_one() {
        let f = SpdFactor::of(&[4.0], 1).unwrap();
        assert!(f.clone().updated(0.5, &mut [1.0]).is_some());
        assert!(f.clone().updated(0.0, &mut [1.0]).is_none());
        assert!(f.updated(-0.0, &mut [1.0]).is_none());
    }

    /// A factor moved to its cap reads back from its state, refusing its
    /// next move as the saved one does: the cap is the most moves a factor
    /// holds, not one past it. A state one past the cap is refused, as a
    /// factor this module could not have made (task 170). Each move is
    /// counted: `MAX_MOVES` of them, and no more, bring a factor to its cap.
    #[test]
    fn a_factor_at_its_cap_of_moves_reads_back_and_one_past_it_is_refused() {
        let mut f = SpdFactor::of(&[4.0, 1.0, 1.0, 3.0], 2).unwrap();
        for moved in 0..SpdFactor::MAX_MOVES {
            assert!(f.can_move() && f.moves() == moved);
            f = f.congruent(&[1.0, 1.0]).unwrap();
        }
        assert!(!f.can_move());
        assert_eq!(f.moves(), SpdFactor::MAX_MOVES);
        let named: SpdFactor =
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&f).unwrap()).unwrap();
        let json: SpdFactor = serde_json::from_str(&serde_json::to_string(&f).unwrap()).unwrap();
        for back in [named, json] {
            assert_eq!(back, f);
            assert_eq!(back.moves(), SpdFactor::MAX_MOVES);
            assert!(!back.can_move());
        }
        let mut past = SpdFactorState::from(f);
        past.moves += 1;
        let over = "a saved fit holds values no fit could have";
        match SpdFactor::try_from(past) {
            Err(e) => assert!(e.contains(over), "{e}"),
            Ok(f) => panic!("loaded with {} moves", f.moves()),
        }
    }

    /// A factor [`FactorWork`] writes over a kept one -- of the same order,
    /// with one of another order kept beside it, above the order at which
    /// the factorization blocks, and one that needed jitter -- is
    /// [`SpdFactor::of`]'s to the bit: every entry of `L`, the attempts, the
    /// jitter and `ln det`; and a matrix no jitter rescues is refused by
    /// both, the kept factor spent (task 298).
    #[test]
    fn a_factor_written_over_a_kept_one_is_the_fresh_one() {
        let mut s = 298u64;
        let mut work = FactorWork::default();
        let (mut over, mut jittered) = (0, 0);
        let orders = [3, 3, 5, 3, 1, 5, 1, 70, 70, 3, 2, 2, 2];
        for (step, &k) in orders.iter().enumerate() {
            let a = match step {
                // Singular: rescued by jitter.
                10 => vec![4.0, 2.0, 2.0, 1.0],
                // Negative definite: no rung rescues it.
                11 => vec![-1.0, 0.0, 0.0, -1.0],
                _ => spd(k, 1e6, &mut s),
            };
            let held = work.spares.iter().any(|f| f.order() == k);
            let before = work.kept();
            let want = SpdFactor::of(&a, k);
            let got = work.factor(&a, k);
            match (want, got) {
                (Some(w), Some(g)) => {
                    let bits = |f: &SpdFactor| -> Vec<u64> {
                        (0..k)
                            .flat_map(|j| (0..k).map(move |i| (i, j)))
                            .map(|(i, j)| f.l[(i, j)].to_bits())
                            .collect()
                    };
                    assert_eq!(bits(&w), bits(&g), "step {step}: L");
                    assert_eq!(w.attempts(), g.attempts(), "step {step}");
                    assert_eq!(w.jitter.to_bits(), g.jitter.to_bits(), "step {step}");
                    assert_eq!(w.log_det().to_bits(), g.log_det().to_bits(), "step {step}");
                    over += usize::from(held);
                    jittered += usize::from(g.attempts() > 0);
                    work.give(g);
                }
                (None, None) => assert_eq!(work.kept(), before - usize::from(held), "step {step}"),
                (w, g) => panic!("step {step}: {:?} against {:?}", w.is_some(), g.is_some()),
            }
        }
        // Six written over a kept factor (of orders 3, 3, 5, 1, 70, 3), the
        // singular one jittered; the refused one spent the kept factor of
        // order 2, and the last made it again.
        assert_eq!((over, jittered), (6, 1));
        assert_eq!(work.kept(), 5, "one of each order: 3, 5, 1, 70, 2");
        // It shows none of what it keeps, and a copy keeps none of it; two
        // are equal whatever they keep (task 307).
        assert_eq!(format!("{work:?}"), "FactorWork");
        assert_eq!(work.clone().kept(), 0);
        assert!(work == FactorWork::default());
        assert_eq!(format!("{:?}", CholWork::default()), "CholWork");
    }

    /// A factor of an order already held is written into the matrix that
    /// holds it, never a new one: by [`FactorWork::factor`] over a kept
    /// factor, and by `clone_from` over a factor of the source's order --
    /// the same storage, holding the fresh factor's bits. One of another
    /// order is made afresh, as it must be, and is the source to the bit
    /// all the same (task 307: the size checks that choose between the two
    /// went untested, since either way gives the same numbers).
    #[test]
    fn a_factor_of_a_held_order_is_written_into_the_held_matrix() {
        let mut s = 307u64;
        let mut work = FactorWork::default();
        let bits = |f: &SpdFactor| -> Vec<u64> {
            let k = f.order();
            (0..k * k)
                .map(|ij| f.l[(ij % k, ij / k)].to_bits())
                .collect()
        };
        // Below and above the order at which the factorization blocks.
        for k in [1usize, 3, 70] {
            let first = work.factor(&spd(k, 1e3, &mut s), k).unwrap();
            let held = first.l.as_ptr();
            work.give(first);
            let a = spd(k, 1e6, &mut s);
            let got = work.factor(&a, k).unwrap();
            assert_eq!(got.l.as_ptr(), held, "k {k}: written over the kept one");
            assert_eq!(bits(&got), bits(&SpdFactor::of(&a, k).unwrap()), "k {k}");

            let source = SpdFactor::of(&spd(k, 1e2, &mut s), k).unwrap();
            let mut copy = got.clone();
            let storage = copy.l.as_ptr();
            assert_ne!(storage, source.l.as_ptr());
            copy.clone_from(&source);
            assert_eq!(
                copy.l.as_ptr(),
                storage,
                "k {k}: copied into its own matrix"
            );
            assert!(copy == source, "k {k}");
            assert_eq!(bits(&copy), bits(&source), "k {k}");
            // A copy over a factor of another order takes the source's.
            let mut other = SpdFactor::of(&spd(k + 1, 1e2, &mut s), k + 1).unwrap();
            other.clone_from(&source);
            assert!(other == source, "k {k}");
            assert_eq!(bits(&other), bits(&source), "k {k}");
        }
    }

    /// A system's strict upper triangle is never read: each rung's matrix
    /// is its lower triangle over zeros, and a caller that leaves the upper
    /// triangle holding anything -- a band system written into a kept
    /// buffer leaves the last system's there -- gets the factor of the
    /// symmetric matrix, to the bit (task 307).
    #[test]
    fn a_systems_strict_upper_triangle_is_never_read() {
        let mut s = 3071u64;
        let mut work = FactorWork::default();
        for k in [2usize, 5, 70] {
            for a in [spd(k, 1e4, &mut s), vec![1.0; k * k]] {
                let mut junk = a.clone();
                for i in 0..k {
                    for j in i + 1..k {
                        junk[i * k + j] = if (i + j) % 2 == 0 { f64::NAN } else { -1e300 };
                    }
                }
                let want = SpdFactor::of(&a, k).unwrap();
                for got in [
                    SpdFactor::of(&junk, k).unwrap(),
                    work.factor(&junk, k).unwrap(),
                ] {
                    assert!(got == want, "k {k}");
                    assert_eq!(got.log_det().to_bits(), want.log_det().to_bits(), "k {k}");
                    work.give(got);
                }
            }
        }
    }
}
