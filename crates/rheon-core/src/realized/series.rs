//! One return series of a [`super::Realized`]: its compensated sums, the
//! last returns its next products are formed with, a window's terms and
//! Lee and Mykland's own window of products.
//!
//! **Math library.** Lee and Mykland's jump flag calls `libm::erfc` (no
//! platform counterpart on `f64`) and `libm::log` because the tail comparison
//! decides a discrete jump flag (`1` or `0`), `libm::log1p` with them,
//! alongside `libm::cbrt`.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::{BNS_THETA, BV_SCALE, Held, OUTPUTS_PER_TARGET, TQ_SCALE, TV_SCALE};

/// `hi + lo += x` by Knuth's TwoSum: the rounding of `hi + x` is found
/// exactly whatever the two sizes and goes into `lo`, so a window can take
/// back a term larger than what is left (a jump leaving) and keep the
/// digits; Kahan's step (`crate::comp::add`) is exact only while the step is
/// the smaller.
///
/// A sum that would pass the largest double is held at it, `lo` 0: the
/// largest sum a double holds, a bound on the sum, where `inf` is one no
/// decay ever brings back (its next take-back would be `inf − inf`). Below
/// it nothing moves, to the bit.
pub(super) fn add(hi: &mut f64, lo: &mut f64, x: f64) {
    let s = *hi + x;
    if s.abs() >= f64::MAX {
        *hi = f64::MAX.copysign(s);
        *lo = 0.0;
        return;
    }
    let bb = s - *hi;
    *lo += (*hi - (s - bb)) + (x - bb);
    *hi = s;
}

/// Whether taking the term `x` back from a compensated sum left `rest`
/// keeps too little of it. The pair holds a sum to about `ε²` of the
/// largest term it has held, so once a term leaves that is more than `1/ε`
/// times what is left (a return near the bound leaving a window of
/// ordinary ones), what is left is rounding of it, and it is summed again
/// from the terms held.
pub(super) fn lost(x: f64, rest: f64) -> bool {
    x.abs() * f64::EPSILON > rest.abs()
}

/// The sums a target keeps, as indices into its pairs.
const NW: usize = 0;
const RV: usize = 1;
const BV: usize = 2;
const TV: usize = 3;
const TQ: usize = 4;
const PW: usize = 5;
/// The returns' squared weights, decayed twice over: with `n`'s weight,
/// Kish's effective count `n² / Σw²`.
const W2: usize = 6;
/// The products' squared weights, decayed twice over: with `p`'s weight,
/// Kish's effective count of the products `σ_i` is read from.
const PW2: usize = 7;
pub(super) const SUMS: usize = 8;

/// One row's terms of a series in a window, each at the row's weight, and
/// how many of its products were taken: 1 for its product with the return
/// before it, 2 for its triple too, which a product takes only when every
/// return in it is in the window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Entry {
    seq: u64,
    w: f64,
    rv: f64,
    bv: f64,
    tv: f64,
    tq: f64,
    links: u8,
}

impl Entry {
    /// Its numbers, in bytes: 7 of 8.
    pub(super) const BYTES: u64 = 8 * 7;
}

/// Lee and Mykland's window of `K`: the products of the `K − 1` returns
/// before the row, each at its later row's weight, and their compensated
/// sums.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct LmRing {
    /// `(w a_j a_{j−1}, w)`, oldest first; at most `K − 2`.
    products: VecDeque<(f64, f64)>,
    p_hi: f64,
    p_lo: f64,
    w_hi: f64,
    w_lo: f64,
    /// The products' squared weights, for Kish's count of them.
    w2_hi: f64,
    w2_lo: f64,
}

impl LmRing {
    fn new() -> Self {
        Self {
            products: VecDeque::new(),
            p_hi: 0.0,
            p_lo: 0.0,
            w_hi: 0.0,
            w_lo: 0.0,
            w2_hi: 0.0,
            w2_lo: 0.0,
        }
    }

    /// The bytes of a ring of `K`: `16 (K − 2)` and its six sums.
    pub(super) fn bytes(k: usize) -> u64 {
        (k.saturating_sub(2) as u64)
            .saturating_mul(16)
            .saturating_add(48)
    }

    fn push(&mut self, wp: f64, w: f64, k: usize) {
        self.products.push_back((wp, w));
        add(&mut self.p_hi, &mut self.p_lo, wp);
        add(&mut self.w_hi, &mut self.w_lo, w);
        add(&mut self.w2_hi, &mut self.w2_lo, w * w);
        if self.products.len() > k - 2
            && let Some((wp, w)) = self.products.pop_front()
        {
            let held = [self.p_hi, self.w_hi, self.w2_hi].map(|h| h.abs() == f64::MAX);
            add(&mut self.p_hi, &mut self.p_lo, -wp);
            add(&mut self.w_hi, &mut self.w_lo, -w);
            add(&mut self.w2_hi, &mut self.w2_lo, -(w * w));
            if held.contains(&true)
                || lost(wp, self.p_hi + self.p_lo)
                || lost(w, self.w_hi + self.w_lo)
                || lost(w * w, self.w2_hi + self.w2_lo)
            {
                self.resum();
            }
        }
    }

    /// The sums summed again from the products held.
    fn resum(&mut self) {
        #[cfg(test)]
        RESUMS.with(|c| c.set(c.get() + 1));
        (self.p_hi, self.p_lo, self.w_hi, self.w_lo) = (0.0, 0.0, 0.0, 0.0);
        (self.w2_hi, self.w2_lo) = (0.0, 0.0);
        for &(wp, w) in &self.products {
            add(&mut self.p_hi, &mut self.p_lo, wp);
            add(&mut self.w_hi, &mut self.w_lo, w);
            add(&mut self.w2_hi, &mut self.w2_lo, w * w);
        }
    }

    /// Kish's count of the products held, `(Σw)² / Σw²`; 0 with none.
    fn count(&self) -> f64 {
        kish(self.w_hi + self.w_lo, self.w2_hi + self.w2_lo)
    }

    /// `σ²`, the weighted mean of the products held.
    fn variance(&self) -> f64 {
        (self.p_hi + self.p_lo) / (self.w_hi + self.w_lo)
    }

    fn weight(&self) -> f64 {
        self.w_hi + self.w_lo
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Series {
    /// The sums' high parts, `[n, rv, bv, tv, tq, p, Σw²]`.
    pub(super) hi: [f64; SUMS],
    /// What each high part leaves out ([`add`]).
    pub(super) lo: [f64; SUMS],
    /// `|r|` of the last return learned.
    a1: f64,
    /// `|r|^(1/3)` of the last two returns learned, the latest first.
    c1: f64,
    c2: f64,
    /// How many returns are remembered: 0, 1, or 2 for two or more.
    pub(super) seen: u8,
    /// A window's terms of this series, oldest first.
    #[serde(default)]
    held: VecDeque<Entry>,
    #[serde(default)]
    lm: Option<LmRing>,
}

/// Kish's effective count `w² / w2` of weights summing to `w` whose
/// squares sum to `w2`; 0 where `w2` is not above 0.
fn kish(w: f64, w2: f64) -> f64 {
    if w2 > 0.0 { w * w / w2 } else { 0.0 }
}

/// The relative variance of one product `|r_j| |r_{j−1}|` about the
/// volatility it estimates, adjacent products' covariance included, at
/// normal returns: `π²/4 + π − 3`. A mean of `m` of them has `1/m` of it.
pub(super) const PRODUCT_REL_VAR: f64 =
    std::f64::consts::PI * std::f64::consts::PI / 4.0 + std::f64::consts::PI - 3.0;

/// Lee and Mykland's flag for `L` among `n` returns at significance `α`,
/// `σ_i` the mean of products whose Kish count is `m` (the module docs): 1
/// for a jump, 0 for none, `NaN` where `L` is, where `n ≤ 1` or where no
/// product stands behind `σ_i`.
///
/// The Gumbel threshold `C_n + S_n β*` on `|L|`, `β* = −ln(−ln(1 − α))`, is
/// the paper's for a known `σ`, a per-row level `p_n = 2 Φ̄(c (C_n + S_n β*))` for `c L ~ N(0, 1)`.
/// With `σ_i²` a mean of `m` products, `c L` is Student's t of `ν = 2 m /
/// (π²/4 + π − 3)` degrees of freedom (Satterthwaite), so the flag reads
/// `c |L|` against `t_ν` at the same level: `2 P(t_ν > c |L|) < p_n`,
/// which is the paper's test as `m` grows.
///
/// `ln(1 − α)` is read from `α`, since `1 − α` is 1 in a double for an `α`
/// under 5.6e-17 and the threshold then infinite. Where `p_n` is below the
/// doubles' normal range, at an `n` just above 1 or a small `α`, the two
/// tails are compared by their logs.
pub(super) fn lm_jump(l: f64, n: f64, m: f64, alpha: f64) -> f64 {
    if !l.is_finite() || n <= 1.0 || m.is_nan() || m <= 0.0 {
        return f64::NAN;
    }
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let g = (2.0 * libm::log(n)).sqrt();
    let c_n = g / c - (libm::log(std::f64::consts::PI) + libm::log(libm::log(n))) / (2.0 * c * g);
    let s_n = 1.0 / (c * g);
    let critical = -libm::log(-libm::log1p(-alpha));
    let threshold = c_n + s_n * critical;
    // Student's t has the heavier tails: a row under the normal threshold
    // is under the t's too, and needs no tail read.
    if l.abs() <= threshold {
        return 0.0;
    }
    let (t, z) = (c * l.abs(), c * threshold);
    let nu = 2.0 * m / PRODUCT_REL_VAR;
    let level = libm::erfc(z * std::f64::consts::FRAC_1_SQRT_2);
    let (tail, level) = if level.is_normal() {
        (2.0 * crate::special::student_t_sf(t, nu), level)
    } else {
        // `erfc(z / √2) = Q(1/2, z²/2)`.
        (
            std::f64::consts::LN_2 + crate::special::ln_student_t_sf(t, nu),
            crate::special::ln_gamma_q(0.5, 0.5 * z * z),
        )
    };
    // `|L|` is past the normal threshold here, so the two tails tie only
    // where the t is the normal to the bit and `c` rounds `|L|` onto the
    // threshold: a jump by the paper's test.
    if tail <= level { 1.0 } else { 0.0 }
}

impl Series {
    /// The numbers a series holds outside a window and `lm_window_rows`, in
    /// bytes: 20 of 8.
    pub(super) const BYTES: u64 = 8 * 20;

    pub(super) fn new(lm_window_rows: Option<usize>) -> Self {
        Self {
            hi: [0.0; SUMS],
            lo: [0.0; SUMS],
            a1: 0.0,
            c1: 0.0,
            c2: 0.0,
            seen: 0,
            held: VecDeque::new(),
            lm: lm_window_rows.map(|_| LmRing::new()),
        }
    }

    fn sum(&self, k: usize) -> f64 {
        self.hi[k] + self.lo[k]
    }

    /// The weight of the series' returns, the papers' `n`.
    pub(super) fn weight(&self) -> f64 {
        self.sum(NW)
    }

    /// The returns a window holds for this series; 0 without a window.
    pub(super) fn held_len(&self) -> usize {
        self.held.len()
    }

    /// Every sum aged by the factor `f`, the squared weights by `f²`.
    pub(super) fn decay(&mut self, f: f64) {
        if f != 1.0 {
            for v in self.hi.iter_mut().chain(self.lo.iter_mut()) {
                *v *= f;
            }
            for k in [W2, PW2] {
                self.hi[k] *= f;
                self.lo[k] *= f;
            }
        }
    }

    /// The count of returns the estimators are of, the papers' `n`: Kish's
    /// effective count of the returns' weights, `(Σw)² / Σw²`, decayed or
    /// in a window. At equal weights without a decay it is the count of
    /// returns, exactly (the sums are compensated, so a window's integer
    /// sums are exact). It is the count the weights are worth, not their
    /// weight `W` (hard rule 8's `n_eff`, which gates `min_weight`): the
    /// variance of a weighted mean is `Σw² / (Σw)²` of one term's. 0 before
    /// a return.
    pub(super) fn count(&self) -> f64 {
        kish(self.sum(NW), self.sum(W2))
    }

    fn add(&mut self, k: usize, x: f64) {
        add(&mut self.hi[k], &mut self.lo[k], x);
    }

    /// The return `r` learned at the weight `w > 0`, a window's row `seq`
    /// where there is a window.
    pub(super) fn learn(
        &mut self,
        r: f64,
        w: f64,
        seq: Option<u64>,
        lm_window_rows: Option<usize>,
    ) {
        let a = r.abs();
        let c = libm::cbrt(a);
        let rv = w * (r * r);
        let bv = w * (a * self.a1);
        let t = c * self.c1 * self.c2;
        let tv = w * (t * t);
        let mut tq = w * ((t * t) * (t * t));
        if !tq.is_finite() {
            // `t⁴` of returns near the bound passes the largest double: the
            // weight goes in first, where `w t²` still fits, and a term past
            // the largest double is held at it, a bound on the term.
            tq = (w * (t * t) * (t * t)).min(f64::MAX);
        }
        // A product is taken where every return in it is held: under a
        // window, only those of its returns the window still has.
        let links = match seq {
            Some(_) => self.seen.min(self.held.len().min(2) as u8),
            None => self.seen,
        };
        self.add(NW, w);
        self.add(W2, w * w);
        self.add(RV, rv);
        if links >= 1 {
            self.add(BV, bv);
            self.add(PW, w);
            self.add(PW2, w * w);
        }
        if links >= 2 {
            self.add(TV, tv);
            self.add(TQ, tq);
        }
        if let Some(seq) = seq {
            self.held.push_back(Entry {
                seq,
                w,
                rv,
                bv,
                tv,
                tq,
                links,
            });
        }
        if let (Some(ring), Some(k)) = (self.lm.as_mut(), lm_window_rows)
            && self.seen >= 1
        {
            ring.push(bv, w, k);
        }
        self.c2 = self.c1;
        self.c1 = c;
        self.a1 = a;
        self.seen = (self.seen + 1).min(2);
    }

    /// The returns the next products reach back to, and Lee and Mykland's
    /// ring, dropped: after a session's edge or a capped gap the return
    /// before is no longer the one before it in time. Every sum is kept.
    pub(super) fn clear_lags(&mut self) {
        (self.a1, self.c1, self.c2, self.seen) = (0.0, 0.0, 0.0, 0);
        if let Some(ring) = self.lm.as_mut() {
            *ring = LmRing::new();
        }
    }

    /// The window's row `seq` has left: this series' return there leaves,
    /// with the product and the triple that reached it.
    pub(super) fn drop_front(&mut self, seq: u64) {
        if self.held.front().is_none_or(|e| e.seq != seq) {
            return;
        }
        let Some(e) = self.held.pop_front() else {
            return;
        };
        let mut again = [false; SUMS];
        self.take(NW, e.w, &mut again);
        self.take(W2, e.w * e.w, &mut again);
        self.take(RV, e.rv, &mut again);
        if let Some(f) = self.held.front().filter(|f| f.links >= 1) {
            let (bv, w) = (f.bv, f.w);
            self.take(BV, bv, &mut again);
            self.take(PW, w, &mut again);
            self.take(PW2, w * w, &mut again);
        }
        if let Some(g) = self.held.get(1).filter(|g| g.links >= 2) {
            let (tv, tq) = (g.tv, g.tq);
            self.take(TV, tv, &mut again);
            self.take(TQ, tq, &mut again);
        }
        if self.held.is_empty() {
            (self.hi, self.lo) = ([0.0; SUMS], [0.0; SUMS]);
            return;
        }
        for k in (0..SUMS).filter(|&k| again[k]) {
            self.rebuild(k);
        }
    }

    /// The term `x` of sum `k` taken back as its row leaves the window,
    /// marked in `again` to be summed again from the terms the window
    /// still holds where taking it back cannot leave the sum: a sum held
    /// at the largest double ([`add`]) is a bound, not a sum, so a term
    /// large enough to move it (a unit in the last place of the largest
    /// double, or more) is not taken from it, and a smaller one leaves the
    /// bound within that unit; and a term that leaves too little of the sum
    /// for its pair to keep ([`lost`]).
    fn take(&mut self, k: usize, x: f64, again: &mut [bool; SUMS]) {
        let held = self.hi[k].abs() == f64::MAX;
        if !held {
            self.add(k, -x);
        }
        if (held && x.abs() >= f64::MAX * f64::EPSILON) || (!held && lost(x, self.sum(k))) {
            again[k] = true;
        }
    }

    /// Sum `k` summed again from the window's terms: a return's own terms
    /// from each it holds, a product from each whose return before it is
    /// held too, a triple from each whose two returns before it are.
    fn rebuild(&mut self, k: usize) {
        #[cfg(test)]
        REBUILDS.with(|c| c.set(c.get() + 1));
        let (mut hi, mut lo) = (0.0, 0.0);
        for (i, e) in self.held.iter().enumerate() {
            let x = match k {
                NW => e.w,
                W2 => e.w * e.w,
                RV => e.rv,
                BV if e.links >= 1 && i >= 1 => e.bv,
                PW if e.links >= 1 && i >= 1 => e.w,
                PW2 if e.links >= 1 && i >= 1 => e.w * e.w,
                TV if e.links >= 2 && i >= 2 => e.tv,
                TQ if e.links >= 2 && i >= 2 => e.tq,
                _ => continue,
            };
            add(&mut hi, &mut lo, x);
        }
        (self.hi[k], self.lo[k]) = (hi, lo);
    }

    /// Whether a restored series has the shape its settings give it: an
    /// `lm_window_rows` ring exactly when one is set and no longer than it, and
    /// a window's entries, in order, only of rows the window holds.
    pub(super) fn has_shape(
        &self,
        lm_window_rows: Option<usize>,
        rows: Option<&VecDeque<Held>>,
    ) -> bool {
        let lm = match (&self.lm, lm_window_rows) {
            (None, None) => true,
            (Some(r), Some(k)) => r.products.len() <= k.saturating_sub(2),
            _ => false,
        };
        let held = match rows {
            None => self.held.is_empty(),
            Some(rows) => {
                self.held
                    .iter()
                    .zip(self.held.iter().skip(1))
                    .all(|(a, b)| a.seq < b.seq)
                    && self.held.iter().all(|e| {
                        e.links <= 2 && rows.binary_search_by_key(&e.seq, |h| h.seq).is_ok()
                    })
            }
        };
        lm && held && self.seen <= 2
    }

    /// The series' outputs into `out`, from its state as it stands, for a
    /// row whose return is `r` (none where the row has none), gated on
    /// `gate_weight >= min_weight` (hard rule 8: the weight reported for the
    /// target). `scale_bv` applies the `NW / PW` weight-ratio factor to
    /// bipower variation (review 2026-12-11, VOL-03 / FABLE-B F6); restored
    /// pre-schema-74 states pass `false` to continue to the bit.
    pub(super) fn read(
        &self,
        r: Option<f64>,
        min_weight: f64,
        gate_weight: f64,
        alpha: f64,
        scale_bv: bool,
        out: &mut Vec<f64>,
    ) {
        if gate_weight < min_weight {
            out.extend([f64::NAN; OUTPUTS_PER_TARGET]);
            return;
        }
        let n = self.count();
        let nw = self.weight();
        let pw = self.sum(PW);
        let rv = self.sum(RV);
        let s_bv = self.sum(BV);
        let bv = if scale_bv && pw > 0.0 && s_bv != 0.0 {
            (BV_SCALE * s_bv) * (nw / pw)
        } else {
            BV_SCALE * s_bv
        };
        let tv = TV_SCALE * self.sum(TV);
        // TQ is of the period the weights' sum spans: its factor is that
        // weight, so TQ/BV² is 1 at a constant volatility whatever the
        // weights, as the paper's is at unit weights.
        let tq_raw = nw * (TQ_SCALE * self.sum(TQ));
        let z = if rv > 0.0 && bv > 0.0 && bv < f64::INFINITY {
            n.sqrt() * (1.0 - bv / rv) / (BNS_THETA * (tq_raw / (bv * bv)).max(1.0)).sqrt()
        } else {
            f64::NAN
        };
        let (sigma2, m) = match &self.lm {
            Some(ring) if ring.weight() > 0.0 => (ring.variance(), ring.count()),
            Some(_) => (f64::NAN, 0.0),
            None => (s_bv / pw, kish(pw, self.sum(PW2))),
        };
        let lm = match r {
            Some(r) if sigma2 > 0.0 => r / sigma2.sqrt(),
            _ => f64::NAN,
        };
        // Fast path: when all six quantities are finite (and their magnitudes
        // do not overflow when summed), skip per-value finiteness checks.
        if (rv + bv + tv + tq_raw + z.abs() + lm.abs()) < f64::INFINITY {
            out.extend_from_slice(&[rv, bv, tv, tq_raw, z, lm, lm_jump(lm, n, m, alpha)]);
        } else {
            Self::read_nonfinite(rv, bv, tv, tq_raw, z, lm, n, m, alpha, out);
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn read_nonfinite(
        rv: f64,
        bv: f64,
        tv: f64,
        tq_raw: f64,
        z: f64,
        lm: f64,
        n: f64,
        m: f64,
        alpha: f64,
        out: &mut Vec<f64>,
    ) {
        #[cfg(test)]
        NONFINITE_READS.with(|c| c.set(c.get() + 1));
        let finite_or_nan = |v: f64| if v.is_finite() { v } else { f64::NAN };
        let lm = finite_or_nan(lm);
        out.extend([
            finite_or_nan(rv),
            finite_or_nan(bv),
            finite_or_nan(tv),
            finite_or_nan(tq_raw),
            finite_or_nan(z),
            lm,
            lm_jump(lm, n, m, alpha),
        ]);
    }
}

// How often this thread has summed Lee and Mykland's window again, and how
// often a window's sum or read a row that was not all finite.
#[cfg(test)]
thread_local! {
    static RESUMS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REBUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static NONFINITE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "series_tests.rs"]
mod tests;
