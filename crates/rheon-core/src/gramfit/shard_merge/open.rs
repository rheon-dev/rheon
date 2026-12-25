//! The open merged state: a merge's exact sums, un-rounded, mergeable again,
//! with a `finalize` that rounds once.
//!
//! A finalized merge is rounded, so a merge of merged states rounds twice,
//! and a tree of merges need not give the bits of one flat merge. An
//! [`OpenEwCov`] holds what the merge needs as exact sums over the shards:
//!
//! ```text
//! W = Σ w_s            Q = Σ q_s            S_i = Σ w_s m_si
//! P_ij = Σ w_s m_si m_sj                    T_ij = Σ w_s c_sij
//! ```
//!
//! with each shard's mean taken as its two parts, `m = hi + lo`, and every
//! product split exactly (Dekker's two-product) before it enters a
//! [`SuperAcc`]. Adding two open states adds their accumulators, which is
//! exact, so it is associative and commutative: any tree of merges, any
//! order, holds the same sums to the bit. [`OpenEwCov::to_ewcov`] then forms
//! the pooled moments (Chan, Golub and LeVeque's union, all shards at once)
//!
//! ```text
//! m_i  = S_i / W
//! c_ij = (W·T_ij + W·P_ij − S_i·S_j) / W²
//! ```
//!
//! each numerator and denominator exact (products of the sums' exact parts
//! in expansion arithmetic) and each quotient rounded once to the nearest
//! double, ties to even ([`div_rn`]). The mean's low part is the remainder
//! `S_i − m_i·W`, exact, divided the same way. One state opened and
//! finalized is its own weight, squared-weight sum, means and co-moments
//! to the bit: its numerator is `w²·c` exactly.
//!
//! The cost is on the merge alone: 272 bytes an accumulator in memory, `2 +
//! k + k(k+1)` of them for `k` columns (`2 + 3k` for the diagonal form),
//! nothing on the per-row path. Saved, an accumulator keeps only the words
//! its value reaches, usually 3 to 6 of the 34.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{SUPER_ACC_WORDS, SuperAcc, serde_val, two_prod};
use crate::ewcov::{EwCov, EwCovDiag};
use crate::exact::Expansion;

/// A [`SuperAcc`] saved as the words its value reaches: those below
/// `start` are 0, those from `start + words.len()` up are the sign's fill.
#[derive(Serialize, Deserialize)]
struct Words {
    neg: bool,
    start: u32,
    words: Vec<u64>,
}

impl Serialize for SuperAcc {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let neg = (self.words[SUPER_ACC_WORDS - 1] >> 63) != 0;
        let fill = if neg { u64::MAX } else { 0 };
        let start = self.words.iter().position(|&w| w != 0).unwrap_or(0);
        let end = self
            .words
            .iter()
            .rposition(|&w| w != fill)
            .map_or(start, |i| (i + 1).max(start));
        Words {
            neg,
            start: start as u32,
            words: self.words[start..end].to_vec(),
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for SuperAcc {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let w = Words::deserialize(d)?;
        let start = w.start as usize;
        let end = start + w.words.len();
        if end > SUPER_ACC_WORDS || (w.neg && start == SUPER_ACC_WORDS) {
            return Err(serde::de::Error::custom(
                "an exact accumulator holds more words than it has: it is damaged",
            ));
        }
        let mut out = SuperAcc::new();
        out.words[start..end].copy_from_slice(&w.words);
        if w.neg {
            out.words[end.max(start)..].fill(u64::MAX);
        }
        if ((out.words[SUPER_ACC_WORDS - 1] >> 63) != 0) != w.neg {
            return Err(serde::de::Error::custom(
                "an exact accumulator's sign does not match its words: it is damaged",
            ));
        }
        Ok(out)
    }
}

/// `a·b·c` added exactly: `a·b = p + e` split, then `p·c` and `e·c`.
fn add_prod3(acc: &mut SuperAcc, a: f64, b: f64, c: f64) {
    let (p, e) = two_prod(a, b);
    acc.add_prod(p, c);
    if e != 0.0 {
        acc.add_prod(e, c);
    }
}

/// `±Σ a_i b_j` into `e`, each product split exactly.
fn add_products(e: &mut Expansion, a: &[f64], b: &[f64], sign: f64) {
    for &x in a {
        for &y in b {
            let (h, l) = two_prod(x, y);
            e.add(sign * h);
            if l != 0.0 {
                e.add(sign * l);
            }
        }
    }
}

fn sign(e: &Expansion) -> i8 {
    match e.parts().last() {
        None => 0,
        Some(&x) if x > 0.0 => 1,
        Some(_) => -1,
    }
}

/// `num − q·den`, exactly.
fn residual(num: &Expansion, q: f64, den: &[f64]) -> Expansion {
    let mut r = num.clone();
    for &d in den {
        let (h, l) = two_prod(q, d);
        r.add(-h);
        if l != 0.0 {
            r.add(-l);
        }
    }
    r
}

/// `num / den` rounded once to the nearest double, ties to even, for an
/// exact numerator and an exact positive denominator (its parts and its
/// rounded value). The quotient of the rounded values is within a few
/// units of the answer; the two adjacent doubles that bracket it are found
/// by the sign of the exact remainder `num − q·den`, and the nearer by the
/// sign of the sum of their two remainders. Outside the range where the
/// two-product is exact (a quotient that underflows or overflows), the
/// quotient of the rounded values is returned.
pub(crate) fn div_rn(num: &Expansion, den: &[f64], den_value: f64) -> f64 {
    if num.parts().is_empty() {
        return 0.0;
    }
    let q0 = num.value() / den_value;
    if !q0.is_normal() {
        return q0;
    }
    let r0 = residual(num, q0, den);
    let (a, ra, b, rb) = match sign(&r0) {
        0 => return q0,
        1 => {
            let (mut a, mut ra) = (q0, r0);
            loop {
                let b = a.next_up();
                let rb = residual(num, b, den);
                if sign(&rb) <= 0 || !b.is_finite() {
                    break (a, ra, b, rb);
                }
                (a, ra) = (b, rb);
            }
        }
        _ => {
            let (mut b, mut rb) = (q0, r0);
            loop {
                let a = b.next_down();
                let ra = residual(num, a, den);
                if sign(&ra) >= 0 || !a.is_finite() {
                    break (a, ra, b, rb);
                }
                (b, rb) = (a, ra);
            }
        }
    };
    if sign(&ra) == 0 {
        return a;
    }
    if sign(&rb) == 0 {
        return b;
    }
    // The answer `x` is nearer `a` when `x − a < b − x`, that is when
    // `ra < −rb` (both scaled by `den > 0`).
    let mut s = ra;
    for &p in rb.parts() {
        s.add(p);
    }
    match sign(&s) {
        -1 => a,
        1 => b,
        _ if a.to_bits() & 1 == 0 => a,
        _ => b,
    }
}

/// The exact sums of one or more [`EwCov`] (or [`EwCovDiag`]) shards: the
/// module's documentation has what it holds, the laws it keeps, and its
/// cost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenEwCov {
    /// The schema of the build that wrote it; another is refused.
    pub(super) schema: u32,
    k: usize,
    /// Only the variances, of an [`EwCovDiag`].
    diag: bool,
    w: SuperAcc,
    /// `None` where any shard had no squared-weight sum.
    q: Option<SuperAcc>,
    s: Vec<SuperAcc>,
    p: Vec<SuperAcc>,
    t: Vec<SuperAcc>,
    rows: u64,
    /// The least shard first-row weight, `precision_scale · W` of each.
    first_weight: Option<f64>,
    precision_prior: f64,
    keeps_runs: bool,
    block_rows: usize,
}

/// `(i, j)` of each co-moment slot: the packed lower triangle, or the
/// diagonal.
fn slots(k: usize, diag: bool) -> Vec<(usize, usize)> {
    if diag {
        (0..k).map(|i| (i, i)).collect()
    } else {
        (0..k).flat_map(|i| (0..=i).map(move |j| (i, j))).collect()
    }
}

#[derive(serde::Deserialize)]
struct Prior {
    precision_prior: f64,
}

impl OpenEwCov {
    fn empty(k: usize, diag: bool) -> Self {
        let n = slots(k, diag).len();
        Self {
            schema: crate::SCHEMA_VERSION,
            k,
            diag,
            w: SuperAcc::new(),
            q: Some(SuperAcc::new()),
            s: vec![SuperAcc::new(); k],
            p: vec![SuperAcc::new(); n],
            t: vec![SuperAcc::new(); n],
            rows: 0,
            first_weight: None,
            precision_prior: 0.0,
            keeps_runs: false,
            block_rows: 0,
        }
    }

    /// The sums of one shard: weight `w`, squared-weight sum `q`, means as
    /// `(hi, lo)`, co-moments `c(slot)`.
    #[allow(clippy::too_many_arguments)]
    fn of_moments(
        mut self,
        w: f64,
        q: Option<f64>,
        mean: impl Fn(usize) -> (f64, f64),
        c: impl Fn(usize, usize) -> f64,
        rows: u64,
        precision_scale: f64,
    ) -> Self {
        self.rows = rows;
        self.q = q.map(|q| {
            let mut a = SuperAcc::new();
            a.add_f64(q);
            a
        });
        if w > 0.0 {
            self.w.add_f64(w);
            let means: Vec<(f64, f64)> = (0..self.k).map(&mean).collect();
            for (i, &(hi, lo)) in means.iter().enumerate() {
                self.s[i].add_prod(w, hi);
                self.s[i].add_prod(w, lo);
            }
            for (n, (i, j)) in slots(self.k, self.diag).into_iter().enumerate() {
                let (a, b) = (means[i], means[j]);
                for x in [a.0, a.1] {
                    for y in [b.0, b.1] {
                        if x != 0.0 && y != 0.0 {
                            add_prod3(&mut self.p[n], w, x, y);
                        }
                    }
                }
                self.t[n].add_prod(w, c(i, j));
            }
            self.first_weight = Some(precision_scale * w);
        }
        self
    }

    /// The open form of one undecayed [`EwCov`].
    pub fn of_ewcov(cov: &EwCov) -> Result<Self, String> {
        let cov = cov.flushed();
        if cov.prior_scale() != 1.0 {
            return Err(
                "ew_cov: cannot shard-merge states with decay. Set half_life to inf.".into(),
            );
        }
        let k = cov.k();
        let mut out = Self::empty(k, false).of_moments(
            cov.n_eff(),
            cov.q_sum(),
            |i| (cov.mean(i), cov.means_lo()[i]),
            |i, j| cov.comoments().get(k, i, j),
            cov.rows_learned(),
            cov.precision_scale(),
        );
        if cov.has_precision_prior() {
            let p: Prior = serde_val::convert(cov.as_ref()).map_err(|e| {
                format!(
                    "ew_cov: could not read precision_prior ({e}). Check that the state is intact."
                )
            })?;
            out.precision_prior = p.precision_prior;
        }
        out.keeps_runs = cov.keeps_runs();
        out.block_rows = cov.block_rows();
        Ok(out)
    }

    /// The open form of one undecayed [`EwCovDiag`].
    pub fn of_ewcov_diag(cov: &EwCovDiag) -> Result<Self, String> {
        if cov.prior_scale() != 1.0 {
            return Err(
                "ew_cov_diag: cannot shard-merge states with decay. Set half_life to inf.".into(),
            );
        }
        let p: Prior = serde_val::convert(cov).map_err(|e| {
            format!(
                "ew_cov_diag: could not read precision_prior ({e}). Check that the state is intact."
            )
        })?;
        let mut out = Self::empty(cov.k(), true).of_moments(
            cov.n_eff(),
            cov.q_sum(),
            // `deviation(i, 0) = −hi − lo` gives back the low part exactly.
            |i| (cov.mean(i), -cov.deviation(i, 0.0) - cov.mean(i)),
            |i, _| cov.comoment(i),
            cov.rows_learned(),
            cov.precision_scale(),
        );
        out.precision_prior = p.precision_prior;
        out.keeps_runs = cov.keeps_runs();
        Ok(out)
    }

    /// The exact sums of `parts` together: associative and commutative, so
    /// any order and any tree of merges hold the same sums to the bit.
    /// Refuses parts of another schema, shape or setting.
    pub fn merge_all(parts: &[&Self]) -> Result<Self, String> {
        let Some((&first, _)) = parts.split_first() else {
            return Err(
                "ew_cov: cannot merge an empty slice of shards. Pass at least one shard.".into(),
            );
        };
        let mut out = Self::empty(first.k, first.diag);
        out.precision_prior = first.precision_prior;
        out.keeps_runs = first.keeps_runs;
        out.block_rows = first.block_rows;
        for &p in parts {
            if p.schema != crate::SCHEMA_VERSION {
                return Err(format!(
                    "ew_cov: an open merge written by schema {} cannot be read by schema {}. \
                     Open the shards' states again with this build.",
                    p.schema,
                    crate::SCHEMA_VERSION
                ));
            }
            if p.k != first.k || p.diag != first.diag {
                return Err(format!(
                    "ew_cov: column count mismatch across shards ({} vs {}), or a diagonal \
                     state beside a full one. Pass shards of one shape.",
                    first.k, p.k
                ));
            }
            if p.precision_prior.to_bits() != first.precision_prior.to_bits() {
                return Err(
                    "ew_cov: shards have different precision_prior values. Pass shards with \
                     matching precision_prior settings."
                        .into(),
                );
            }
            if p.keeps_runs != first.keeps_runs || p.block_rows != first.block_rows {
                return Err(
                    "ew_cov: shards differ in their block size or in whether they keep runs. \
                     Pass shards built with matching settings."
                        .into(),
                );
            }
            out.w.merge_assign(&p.w);
            out.q = match (out.q, &p.q) {
                (Some(a), Some(b)) => Some(a.merge(b)),
                _ => None,
            };
            for (d, s) in out.s.iter_mut().zip(&p.s) {
                d.merge_assign(s);
            }
            for (d, s) in out.p.iter_mut().zip(&p.p) {
                d.merge_assign(s);
            }
            for (d, s) in out.t.iter_mut().zip(&p.t) {
                d.merge_assign(s);
            }
            out.rows = out.rows.saturating_add(p.rows);
            out.first_weight = match (out.first_weight, p.first_weight) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
        }
        Ok(out)
    }

    /// The pooled weight, squared-weight sum, means (two parts each) and
    /// co-moments, each rounded once from the exact sums.
    #[allow(clippy::type_complexity)]
    fn moments(&self) -> (f64, Option<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = self.p.len();
        let w = self.w.to_f64();
        let q = self.q.map(|q| q.to_f64());
        let (mut hi, mut lo, mut c) = (vec![0.0; self.k], vec![0.0; self.k], vec![0.0; n]);
        if w <= 0.0 {
            return (w, q, hi, lo, c);
        }
        let w_parts = self.w.components();
        let s_parts: Vec<Vec<f64>> = self.s.iter().map(SuperAcc::components).collect();
        for i in 0..self.k {
            let mut num = Expansion::new();
            for &x in &s_parts[i] {
                num.add(x);
            }
            hi[i] = div_rn(&num, &w_parts, w);
            let rest = residual(&num, hi[i], &w_parts);
            lo[i] = div_rn(&rest, &w_parts, w);
        }
        let mut den = Expansion::new();
        add_products(&mut den, &w_parts, &w_parts, 1.0);
        let den_parts = den.parts().to_vec();
        let den_value = den.value();
        for (slot, (i, j)) in slots(self.k, self.diag).into_iter().enumerate() {
            let mut num = Expansion::new();
            add_products(&mut num, &w_parts, &self.t[slot].components(), 1.0);
            add_products(&mut num, &w_parts, &self.p[slot].components(), 1.0);
            add_products(&mut num, &s_parts[i], &s_parts[j], -1.0);
            c[slot] = div_rn(&num, &den_parts, den_value);
        }
        (w, q, hi, lo, c)
    }

    /// The prior's scale: the least shard first-row weight over the merged
    /// weight, the one model's scale when that row came first, a convention
    /// otherwise (shards have no order).
    fn precision_scale(&self, w: f64) -> f64 {
        match self.first_weight {
            Some(f) if w > 0.0 && (f / w).is_finite() && f / w > 0.0 => f / w,
            _ => 1.0,
        }
    }

    /// Round the sums once into an [`EwCov`]: the pooled state of every
    /// shard merged into this one.
    pub fn to_ewcov(&self) -> Result<EwCov, String> {
        if self.diag {
            return Err(
                "ew_cov: an open merge of diagonal states finalizes to a diagonal state. Call \
                 to_ewcov_diag."
                    .into(),
            );
        }
        let k = self.k;
        let (w, q, hi, lo, packed) = self.moments();
        let mut full = vec![0.0; k * k];
        for (slot, (i, j)) in slots(k, false).into_iter().enumerate() {
            full[i * k + j] = packed[slot];
            full[j * k + i] = packed[slot];
        }
        #[derive(serde::Serialize)]
        struct EwCovWire<'a> {
            k: usize,
            w_sum: f64,
            q_sum: Option<f64>,
            prior_scale: f64,
            m: &'a [f64],
            c: &'a [f64],
            precision_prior: f64,
            precision_scale: f64,
            runs: crate::Runs,
            rows_learned: u64,
            m_lo: &'a [f64],
        }
        let wire = EwCovWire {
            k,
            w_sum: w,
            q_sum: q,
            prior_scale: 1.0,
            m: &hi,
            c: &full,
            precision_prior: self.precision_prior,
            precision_scale: self.precision_scale(w),
            runs: if self.keeps_runs {
                crate::Runs::new(k)
            } else {
                crate::Runs::off()
            },
            rows_learned: self.rows,
            m_lo: &lo,
        };
        let mut out: EwCov = serde_val::convert(&wire).map_err(|e| {
            format!(
                "ew_cov: could not assemble merged state ({e}). Check that the shards are intact."
            )
        })?;
        if self.block_rows > 0 {
            out.set_block_rows(self.block_rows);
        }
        Ok(out)
    }

    /// Round the sums once into an [`EwCovDiag`].
    pub fn to_ewcov_diag(&self) -> Result<EwCovDiag, String> {
        if !self.diag {
            return Err(
                "ew_cov: an open merge of full states finalizes to a full state. Call to_ewcov."
                    .into(),
            );
        }
        let k = self.k;
        let (w, q, hi, lo, v) = self.moments();
        #[derive(serde::Serialize)]
        struct EwCovDiagWire<'a> {
            k: usize,
            w_sum: f64,
            q_sum: Option<f64>,
            prior_scale: f64,
            m: &'a [f64],
            v: &'a [f64],
            precision_prior: f64,
            precision_scale: f64,
            runs: crate::Runs,
            rows_learned: u64,
            m_lo: &'a [f64],
        }
        let wire = EwCovDiagWire {
            k,
            w_sum: w,
            q_sum: q,
            prior_scale: 1.0,
            m: &hi,
            v: &v,
            precision_prior: self.precision_prior,
            precision_scale: self.precision_scale(w),
            runs: if self.keeps_runs {
                crate::Runs::new(k)
            } else {
                crate::Runs::off()
            },
            rows_learned: self.rows,
            m_lo: &lo,
        };
        serde_val::convert(&wire).map_err(|e| {
            format!(
                "ew_cov_diag: could not assemble merged state ({e}). Check that the shards are \
                 intact."
            )
        })
    }

    /// The accumulators' bytes in memory: `272` each.
    pub fn state_bytes(&self) -> usize {
        super::SUPER_ACC_BYTES
            * (1 + usize::from(self.q.is_some()) + self.s.len() + self.p.len() + self.t.len())
    }
}

#[cfg(test)]
#[path = "open_value_tests.rs"]
mod value_tests;
