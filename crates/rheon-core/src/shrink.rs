//! Shrinkage of a covariance matrix toward a target (docs/PLAN.md task 511):
//! the intensity of Ledoit and Wolf (2004), the oracle-approximating
//! intensity of Chen, Wiesel, Eldar and Hero (2010) in the paper's form (its
//! Eq. 23, not scikit-learn's), and a given one, for `ew_cov`'s second moments and `ew_class`'s class
//! covariances.
//!
//! The shrunk matrix is
//!
//! ```text
//! Σ̂ = (1 − s) S + s T,   T = μ I,   μ = tr S / p,   0 ≤ s ≤ 1
//! ```
//!
//! with `S` the weighted (biased) covariance the accumulator keeps, its
//! divisor the weight `W`, and `p` the features. A given intensity may take
//! a given target `T₀` in place of `μ I`.
//!
//! - **Ledoit-Wolf** (J. Multivariate Analysis 88, 2004, §3.3):
//!   `δ = (‖S‖²_F − p μ²) / p`, `β = (F − ‖S‖²_F) / (p n)`, `β ← min(β, δ)`,
//!   `s = β / δ`, 0 where `β = 0`. `F` is the weighted mean of `|x − m|⁴`
//!   over the rows, which the model keeps by the recursion in [`Fourth`].
//! - **OAS** (Chen, Wiesel, Eldar and Hero, IEEE Trans. Signal Processing 58,
//!   2010, Eq. 23, the limit of their iteration, Eqs. 21 and 22): `α =
//!   ‖S‖²_F / p²`, `s = min(((1 − 2/p) α + μ²) / ((n + 1 − 2/p)(α − μ² /
//!   p)), 1)`, 1 where the denominator is 0. scikit-learn's `OAS` drops the
//!   `2/p` terms, which moves `s` by `O(1/p)`: at two and three features its
//!   form shrinks more than the paper's (0.32 against 0.19 at `p = 2`, `n =
//!   20`) and is further from the true matrix than no shrinkage at all,
//!   where the paper's is nearer; the covariances here are mostly of a few
//!   columns.
//!
//! At `p = 1` both intensities are 0, as scikit-learn's: a single variance
//! is its own target.
//!
//! `n` is Kish's effective size `W² / Q`, `Q` the sum of the squared
//! weights, not the weight `W`: both intensities read `n` through the
//! variance of `S` as a weighted mean of the rows' `z zᵀ`, and the variance
//! of a weighted mean of independent terms is the terms' variance over
//! `W² / Q`. That number is free of the weights' units, where `W` is not,
//! and it is the row count at unit weights without decay, scikit-learn's `n`.

use serde::{Deserialize, Serialize};

use crate::ewcov::row_at;

/// How an `ew_cov`'s second moments, or an `ew_class`'s class covariances,
/// are shrunk toward a target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shrinkage {
    /// Ledoit and Wolf's intensity, toward `μ I`.
    LedoitWolf,
    /// The oracle-approximating intensity, the paper's Eq. 23 (not
    /// scikit-learn's form), toward `μ I`.
    Oas,
    /// A given intensity, in `[0, 1]`, toward `μ I`, or toward `target`: a
    /// symmetric positive semidefinite matrix given as its lower triangle's
    /// rows, packed (entry `(i, j)`, `j ≤ i`, at `i(i + 1)/2 + j`), in the
    /// features' units.
    Fixed {
        intensity: f64,
        #[serde(default)]
        target: Option<Vec<f64>>,
    },
}

impl Shrinkage {
    /// Whether the intensity reads the rows' fourth moments ([`Fourth`]).
    pub fn needs_fourth(&self) -> bool {
        matches!(self, Self::LedoitWolf)
    }

    /// The name a message gives it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::LedoitWolf => "ledoit_wolf",
            Self::Oas => "oas",
            Self::Fixed { .. } => "fixed",
        }
    }

    /// Refuse an intensity outside `[0, 1]`, and a target not of `k`
    /// features, not finite, or not positive semidefinite. `model` names the
    /// model in the message.
    pub fn validate(&self, model: &str, k: usize) -> Result<(), String> {
        let Self::Fixed { intensity, target } = self else {
            return Ok(());
        };
        if !(intensity.is_finite() && (0.0..=1.0).contains(intensity)) {
            return Err(format!(
                "{model}: the shrinkage intensity must be at least 0 and at most 1, but it is \
                 {intensity}. Set it to the share of the target in the shrunk matrix, such as 0.1."
            ));
        }
        let Some(t) = target else {
            return Ok(());
        };
        if t.len() != row_at(k) {
            return Err(format!(
                "{model}: the shrinkage target must hold the lower triangle of a {k} by {k} \
                 matrix, {} numbers, but it holds {}. Give row i's entries up to and including \
                 the diagonal, row after row.",
                row_at(k),
                t.len()
            ));
        }
        if t.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "{model}: the shrinkage target must be finite, but it holds a NaN or an \
                 infinity. Give a finite matrix."
            ));
        }
        if !is_psd(t, k) {
            return Err(format!(
                "{model}: the shrinkage target must be positive semidefinite, but it has a \
                 negative eigenvalue: a shrunk covariance would not be one. Give a covariance \
                 matrix as the target."
            ));
        }
        Ok(())
    }
}

/// Whether the symmetric matrix of packed lower rows `t` has no eigenvalue
/// below `-64 ε` times its largest magnitude: one decomposition, at the
/// build, never on a row.
fn is_psd(t: &[f64], k: usize) -> bool {
    use faer::prelude::*;
    let get = |i: usize, j: usize| t[row_at(i.max(j)) + i.min(j)];
    let mat = Mat::from_fn(k, k, get);
    let Some((s, _)) = crate::solve::self_adjoint_eigen(mat.as_ref()) else {
        return false;
    };
    let top = s.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    s.iter().all(|&v| v >= -64.0 * f64::EPSILON * top)
}

/// `tr S` and `‖S‖²_F` of the symmetric matrix whose packed lower rows are
/// `c`: each off-diagonal entry counted twice.
pub(crate) fn trace_and_frobenius(c: &[f64], k: usize) -> (f64, f64) {
    // Every packed entry's square in one pass over the rows, four sums
    // apart so the pass vectorises, and the diagonal's beside it.
    let mut acc = [0.0; 4];
    let (chunks, rest) = c.as_chunks::<4>();
    for ch in chunks {
        for (a, v) in acc.iter_mut().zip(ch) {
            *a += v * v;
        }
    }
    let all = (acc[0] + acc[1]) + (acc[2] + acc[3]) + rest.iter().map(|v| v * v).sum::<f64>();
    let mut tr = 0.0;
    let mut diag = 0.0;
    for i in 0..k {
        let d = c[row_at(i) + i];
        tr += d;
        diag += d * d;
    }
    (tr, 2.0 * all - diag)
}

/// Ledoit and Wolf's intensity from `tr S`, `‖S‖²_F`, the rows' weighted
/// mean of `|x − m|⁴` and Kish's size `n`: `min(β, δ) / δ`, with `β` held
/// at 0 below (it is `E‖zzᵀ‖² − ‖E zzᵀ‖²`, never negative but in its
/// rounding). 0 at `p = 1` and where `δ` is not above 0 (`S` a multiple of
/// the identity, the target already); NaN where `n` is not known.
pub fn ledoit_wolf(p: usize, tr: f64, frob2: f64, fourth: f64, n: Option<f64>) -> f64 {
    if p <= 1 {
        return 0.0;
    }
    let Some(n) = n.filter(|n| *n > 0.0 && n.is_finite()) else {
        return f64::NAN;
    };
    let pf = p as f64;
    let mu = tr / pf;
    let delta = (frob2 - pf * mu * mu) / pf;
    // Not above 0, a NaN included.
    if delta.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0.0;
    }
    let beta = ((fourth - frob2) / (pf * n)).max(0.0).min(delta);
    if beta == 0.0 { 0.0 } else { beta / delta }
}

/// The oracle-approximating intensity, the paper's Eq. 23, from `tr S`,
/// `‖S‖²_F` and Kish's size `n`: `min(((1 − 2/p) α + μ²) / ((n + 1 −
/// 2/p)(α − μ²/p)), 1)`, `α = ‖S‖²_F / p²`; 1 where the denominator is not
/// above 0 (`S` a multiple of the identity: shrinking moves nothing); 0 at
/// `p = 1`; NaN where `n` is not known.
pub fn oas(p: usize, tr: f64, frob2: f64, n: Option<f64>) -> f64 {
    if p <= 1 {
        return 0.0;
    }
    let Some(n) = n.filter(|n| *n > 0.0 && n.is_finite()) else {
        return f64::NAN;
    };
    let pf = p as f64;
    let alpha = frob2 / (pf * pf);
    let mu = tr / pf;
    let mu2 = mu * mu;
    let two_p = 2.0 / pf;
    let num = (1.0 - two_p) * alpha + mu2;
    let den = (n + 1.0 - two_p) * (alpha - mu2 / pf);
    if den.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        1.0
    } else {
        (num / den).min(1.0)
    }
}

/// `(1 − s) c + s T` into `dst`, both packed lower rows of `k × k`: `T` the
/// given target, or `μ I` with `μ = tr c / k`.
pub(crate) fn shrink_into(c: &[f64], k: usize, s: f64, target: Option<&[f64]>, dst: &mut [f64]) {
    debug_assert_eq!(c.len(), row_at(k));
    debug_assert_eq!(dst.len(), row_at(k));
    let keep = 1.0 - s;
    match target {
        Some(t) => {
            for ((d, &v), &tv) in dst.iter_mut().zip(c).zip(t) {
                *d = keep * v + s * tv;
            }
        }
        None => {
            let tr: f64 = (0..k).map(|i| c[row_at(i) + i]).sum();
            let toward = s * (tr / k as f64);
            for (d, &v) in dst.iter_mut().zip(c) {
                *d = keep * v;
            }
            for i in 0..k {
                let at = row_at(i) + i;
                dst[at] = keep * c[at] + toward;
            }
        }
    }
}

/// The rows' third and fourth central moments that Ledoit and Wolf's
/// intensity reads, kept in the mean form beside the co-moments: `t =
/// E_w[|z|² z]` (`p` numbers) and `f = E_w[|z|⁴]`, `z = x − m`, about the
/// same mean `m`. 8 `(p + 1)` bytes, whatever the stream's length.
///
/// A row of weight `w` moves the mean by `u = b d`, `d = x − m`, `a = λW /
/// W'`, `b = w / W'`, and every row's deviation by `−u`; expanding `|z − u|²
/// (z − u)` and `|z − u|⁴` over rows whose weighted mean of `z` is 0:
///
/// ```text
/// t' = a (t − tr(C) u − 2 C u − |u|² u)                    + b (1 − b)³ |d|² d
/// f' = a (f + 4 uᵀ C u + |u|⁴ − 4 t·u + 2 |u|² tr C)       + b (1 − b)⁴ |d|⁴
/// ```
///
/// with `C` the co-moments before the row. A row of weight 0 (`a = 1`,
/// `b = 0`) leaves both to the bit.
///
/// **At a power of two.** `f` is a fourth power of the deviations, past the
/// largest double from deviations of about `1e77`, which the inputs may
/// reach, and a sum that left the doubles stayed infinite, or not a number,
/// for good. So both are kept as the moments of `z · 2^-s`, `t · 8^s` and
/// `f · 16^s`, beside the exponent `s`. While `|d|²` and `tr C` are at most
/// `2^300` and `f` at most `2^700`, no term of the step passes `2^702`, and
/// `s` is 0: every operation is the plain one, to the bit, and a state
/// writes no `s`, the bytes it had before. Past them the scale moves first,
/// by an exact power of two, to where the row's `|d|` and `√tr C` are at
/// most `2^128`, `f` at most `2^700` and `|t|` at most `2^525`, and back to
/// 0 once those hold there. A product of exact powers of two rounds as the
/// plain one does, so a stream that never leaves the doubles reads the same
/// bits either way.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fourth {
    pub(crate) t: Vec<f64>,
    pub(crate) f: f64,
    #[serde(default, skip_serializing_if = "crate::sqsum::is_zero")]
    pub(crate) s: i32,
}

/// `2^300`: the plain step's bound on `|d|²` and `tr C`.
const PLAIN_SQ: f64 = f64::from_bits((300 + 1023) << 52);
/// `2^700`: the plain step's bound on `f`.
const PLAIN_F: f64 = f64::from_bits((700 + 1023) << 52);

/// The least `n` with `x ≤ 2^(limit + per n)`, `x`'s binary exponent read
/// by `frexp`, below 0 where `x` is under `2^limit`; where `x` is 0, one
/// that bounds no scale.
pub(crate) fn steps_past(x: f64, limit: i64, per: i64) -> i64 {
    if x.is_nan() || x <= 0.0 {
        return -100_000;
    }
    let (_, e) = crate::held_median::frexp(x);
    -((limit - e).div_euclid(per))
}

impl Fourth {
    pub fn new(k: usize) -> Self {
        Self {
            t: vec![0.0; k],
            f: 0.0,
            s: 0,
        }
    }

    /// Whether it is of `k` features, at a scale a row in the doubles
    /// takes it to.
    pub fn has_shape(&self, k: usize) -> bool {
        self.t.len() == k && (0..=1200).contains(&self.s)
    }

    /// The weighted mean of `|x − m|⁴`: infinite past the largest double,
    /// where [`Self::scaled`] holds it.
    pub fn f(&self) -> f64 {
        crate::sqsum::ldexp(self.f, 4 * i64::from(self.s))
    }

    /// The weighted mean of `|x − m|⁴` at its power of two, `(f, s)`: the
    /// mean is `f · 16^s`.
    pub fn scaled(&self) -> (f64, i32) {
        (self.f, self.s)
    }

    /// The weighted mean of `|x − m|² (x − m)`, at the power `8^s` of
    /// [`Self::scaled`]'s `s`.
    pub fn t(&self) -> &[f64] {
        &self.t
    }

    /// The row's step, `c` the co-moments' packed lower rows before it, `d`
    /// its deviation from the mean before it, `a` and `b` its mixing
    /// factors. `cu` is scratch, `2k` long.
    pub(crate) fn learn(&mut self, c: &[f64], d: &[f64], a: f64, b: f64, cu: &mut Vec<f64>) {
        if b == 0.0 && a == 1.0 {
            return;
        }
        if self.s == 0 && self.learn_plain(c, d, a, b, cu) {
            return;
        }
        self.learn_scaled(c, d, a, b, cu);
    }

    /// [`Self::learn`] at scale 0, `true` where it took the step: `false`,
    /// nothing written, where a term could pass the doubles.
    #[inline]
    fn learn_plain(&mut self, c: &[f64], d: &[f64], a: f64, b: f64, cu: &mut Vec<f64>) -> bool {
        let k = d.len();
        // `u = b d` in the first half of `cu`, and `C u` in the second,
        // from the packed lower rows, each entry read once: row `i`'s
        // entries below the diagonal are a dot product with `u` for
        // `(C u)_i` and an update of `(C u)_j` by `c_ij u_i`.
        cu.clear();
        cu.extend(d.iter().map(|di| b * di));
        cu.resize(2 * k, 0.0);
        let (u, cu) = cu.split_at_mut(k);
        let mut tr = 0.0;
        for i in 0..k {
            let at = row_at(i);
            let row = &c[at..at + i];
            let ui = u[i];
            let (head, rest) = cu.split_at_mut(i);
            let mut acc = 0.0;
            for ((h, &cij), &uj) in head.iter_mut().zip(row).zip(&u[..i]) {
                acc += cij * uj;
                *h += cij * ui;
            }
            let cii = c[at + i];
            tr += cii;
            rest[0] += acc + cii * ui;
        }
        let mut uu = 0.0;
        let mut ucu = 0.0;
        let mut tu = 0.0;
        let mut dd = 0.0;
        for i in 0..k {
            let ui = u[i];
            uu += ui * ui;
            ucu += ui * cu[i];
            tu += self.t[i] * ui;
            dd += d[i] * d[i];
        }
        // Not inside, a NaN included.
        let inside = dd <= PLAIN_SQ && tr <= PLAIN_SQ && self.f <= PLAIN_F;
        if !inside {
            return false;
        }
        let nb = 1.0 - b;
        let nb2 = nb * nb;
        let row3 = b * nb2 * nb * dd;
        for i in 0..k {
            let ui = u[i];
            self.t[i] = a * (self.t[i] - tr * ui - 2.0 * cu[i] - uu * ui) + row3 * d[i];
        }
        self.f =
            a * (self.f + 4.0 * ucu + uu * uu - 4.0 * tu + 2.0 * uu * tr) + b * nb2 * nb2 * dd * dd;
        true
    }

    /// [`Self::learn`] at a power of two: the scale moved first to where the
    /// row and the moments held fit (the type's docs), then the plain step's
    /// arithmetic on `d · 2^-s` and `C · 4^-s`. Moments that left the
    /// doubles before the scale was kept (a state of an earlier build) are
    /// restarted at 0 from this row.
    #[cold]
    #[inline(never)]
    fn learn_scaled(&mut self, c: &[f64], d: &[f64], a: f64, b: f64, cu: &mut Vec<f64>) {
        let k = d.len();
        if !(self.f.is_finite() && self.t.iter().all(|v| v.is_finite())) {
            self.t.fill(0.0);
            self.f = 0.0;
            self.s = 0;
        }
        let dd: f64 = d.iter().map(|v| v * v).sum();
        let tr: f64 = (0..k).map(|i| c[row_at(i) + i]).sum();
        let held = i64::from(self.s);
        let tmax = self.t.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let to = [
            steps_past(dd.max(tr), 256, 2),
            held + steps_past(self.f, 700, 4),
            held + steps_past(tmax, 525, 3),
        ]
        .into_iter()
        .fold(0, i64::max);
        if to != held {
            let by = to - held;
            for v in &mut self.t {
                *v = crate::sqsum::ldexp(*v, -3 * by);
            }
            self.f = crate::sqsum::ldexp(self.f, -4 * by);
            self.s = to as i32;
        }
        let sd = crate::sqsum::ldexp(1.0, -to);
        let sc = sd * sd;
        cu.clear();
        cu.extend(d.iter().map(|di| b * (di * sd)));
        cu.resize(2 * k, 0.0);
        let (u, cu) = cu.split_at_mut(k);
        let mut tr = 0.0;
        for i in 0..k {
            let at = row_at(i);
            let row = &c[at..at + i];
            let ui = u[i];
            let (head, rest) = cu.split_at_mut(i);
            let mut acc = 0.0;
            for ((h, &cij), &uj) in head.iter_mut().zip(row).zip(&u[..i]) {
                let cij = cij * sc;
                acc += cij * uj;
                *h += cij * ui;
            }
            let cii = c[at + i] * sc;
            tr += cii;
            rest[0] += acc + cii * ui;
        }
        let mut uu = 0.0;
        let mut ucu = 0.0;
        let mut tu = 0.0;
        let mut dd = 0.0;
        for i in 0..k {
            let ui = u[i];
            let di = d[i] * sd;
            uu += ui * ui;
            ucu += ui * cu[i];
            tu += self.t[i] * ui;
            dd += di * di;
        }
        let nb = 1.0 - b;
        let nb2 = nb * nb;
        let row3 = b * nb2 * nb * dd;
        for i in 0..k {
            let ui = u[i];
            self.t[i] = a * (self.t[i] - tr * ui - 2.0 * cu[i] - uu * ui) + row3 * (d[i] * sd);
        }
        self.f =
            a * (self.f + 4.0 * ucu + uu * uu - 4.0 * tu + 2.0 * uu * tr) + b * nb2 * nb2 * dd * dd;
    }
}

/// What a shrunk accumulator keeps beside its moments: the fourth moments
/// Ledoit and Wolf's intensity reads (absent for the others), and Kish's
/// size as of the last row that moved the moments.
///
/// Kish's size is kept, not read from `W` and `Q` each row, because a row
/// that only ages the moments -- one of weight 0, or a gap -- multiplies
/// `W` by `λ` and `Q` by `λ²`, and `(λW)² / (λ²Q)` is not `W² / Q` to the
/// last bit: read afresh it would move the intensity, and the shrunk
/// matrix, on a row that learned nothing (hard rule 9). 8 bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShrinkState {
    pub(crate) fourth: Option<Fourth>,
    pub(crate) kish: Option<f64>,
}

impl ShrinkState {
    pub fn new(shrinkage: &Shrinkage, k: usize) -> Self {
        Self {
            fourth: shrinkage.needs_fourth().then(|| Fourth::new(k)),
            kish: None,
        }
    }

    /// Whether it holds what `shrinkage` reads, of `k` features (the fourth
    /// moments at a scale a row in the doubles takes them to).
    pub fn fits(&self, shrinkage: &Shrinkage, k: usize) -> bool {
        match &self.fourth {
            Some(f) => shrinkage.needs_fourth() && f.has_shape(k),
            None => !shrinkage.needs_fourth(),
        }
    }

    /// Kish's size as of the last learned row.
    pub fn kish(&self) -> Option<f64> {
        self.kish
    }

    /// The fourth moments, under Ledoit and Wolf's intensity.
    pub fn fourth(&self) -> Option<&Fourth> {
        self.fourth.as_ref()
    }
}

/// The intensity `shrinkage` gives the co-moments `c` (packed lower rows,
/// `k × k`), with Kish's size `n` and the rows' fourth moments `fourth`
/// (Ledoit and Wolf's alone reads them), at its power of two: `(f, s)`, the
/// mean `f · 16^s` ([`Fourth::scaled`]). At `s` other than 0, `‖C‖²_F` may
/// be past the doubles, and the intensity, the same at every scale of the
/// deviations, is read from `C · 4^-s` beside `f`.
pub(crate) fn intensity(
    shrinkage: &Shrinkage,
    c: &[f64],
    k: usize,
    n: Option<f64>,
    fourth: Option<(f64, i32)>,
) -> f64 {
    match shrinkage {
        Shrinkage::Fixed { intensity, .. } => *intensity,
        Shrinkage::Oas => {
            let (tr, frob2) = trace_and_frobenius(c, k);
            oas(k, tr, frob2, n)
        }
        Shrinkage::LedoitWolf => match fourth {
            Some((f, 0)) => {
                let (tr, frob2) = trace_and_frobenius(c, k);
                ledoit_wolf(k, tr, frob2, f, n)
            }
            Some((f, s)) => {
                let sc = crate::sqsum::ldexp(1.0, -2 * i64::from(s));
                let at: Vec<f64> = c.iter().map(|v| v * sc).collect();
                let (tr, frob2) = trace_and_frobenius(&at, k);
                ledoit_wolf(k, tr, frob2, f, n)
            }
            None => f64::NAN,
        },
    }
}

#[cfg(test)]
mod tests;
