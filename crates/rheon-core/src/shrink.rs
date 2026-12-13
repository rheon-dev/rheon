//! Shrinkage of a covariance matrix toward a target (docs/PLAN.md task 511):
//! the intensity of Ledoit and Wolf (2004), the oracle-approximating
//! intensity of Chen, Wiesel, Eldar and Hero (2010) in the paper's form (its
//! Eq. 23, not scikit-learn's), and a given one, for `ew_cov`'s second moments and `ew_class`'s class
//! covariances.
//!
//! Two built-in targets are supported, plus a user-supplied PSD matrix for a
//! fixed intensity:
//!
//! - **Diagonal target** (`"diagonal"`, the default in specs; Schaefer &
//!   Strimmer 2005 Target D):
//!
//!   ```text
//!   Σ̂ = (1 − s) S + s diag(S),   0 ≤ s ≤ 1
//!   ```
//!
//!   with `s` computed on the correlation matrix `R = D⁻¹ S D⁻¹` (`D =
//!   diag(√S_ii)`, `tr R = q` over the `q` positive-variance features). This
//!   is equivariant under per-feature rescaling: `Σ̂(D X) = D Σ̂(X) D`, so
//!   correlations, partial correlations, Mahalanobis distances and Gaussian
//!   discriminants do not depend on feature units.
//! - **Spherical identity target** (`"identity"`):
//!
//!   ```text
//!   Σ̂ = (1 − s) S + s T,   T = μ I,   μ = tr S / p,   0 ≤ s ≤ 1
//!   ```
//!
//!   which shrinks eigenvalues together when all features share one unit
//!   (matching scikit-learn's `LedoitWolf`, `ShrunkCovariance` and the paper's
//!   `OAS` in raw units).
//!
//! with `S` the weighted (biased) covariance the accumulator keeps, its
//! divisor the weight `W`, and `p` the features. A given intensity may take
//! a given target `T₀` in place of `diag(S)` or `μ I`.
//!
//! - **Ledoit-Wolf** (J. Multivariate Analysis 88, 2004, §3.3):
//!   `δ = (‖S‖²_F − p μ²) / p`, `β = (F − ‖S‖²_F) / (p n)`, `β ← min(β, δ)`,
//!   `s = β / δ`, 0 where `β = 0`. Under `"identity"`, `F` is the weighted mean
//!   of `|x − m|⁴` over the rows ([`Fourth`]). Under `"diagonal"`, `R` takes
//!   the place of `S` and `F` is the weighted mean of `‖D⁻¹(x − m)‖⁴`,
//!   computed exactly from the per-feature fourth cross-moments
//!   `E_w[z_i² z_j²]` ([`DiagFourth`]).
//! - **OAS** (Chen, Wiesel, Eldar and Hero, IEEE Trans. Signal Processing 58,
//!   2010, Eq. 23, the limit of their iteration, Eqs. 21 and 22): `α =
//!   ‖S‖²_F / p²`, `s = min(((1 − 2/p) α + μ²) / ((n + 1 − 2/p)(α − μ² /
//!   p)), 1)`, 1 where the denominator is 0. Under `"diagonal"`, the same
//!   function is called directly on `R`. scikit-learn's `OAS` drops the
//!   `2/p` terms, which moves `s` by `O(1/p)`: at two and three features its
//!   form shrinks more than the paper's (0.32 against 0.19 at `p = 2`, `n =
//!   20`) and is further from the true matrix than no shrinkage at all,
//!   where the paper's is nearer; the covariances here are mostly of a few
//!   columns.
//!
//! At `p = 1` (or `q ≤ 1` positive-variance features under `"diagonal"`) both
//! intensities are 0, as scikit-learn's: a single variance is its own target.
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
    /// Ledoit and Wolf's intensity, toward `μ I` (`shrinkage_target = "identity"`).
    LedoitWolf,
    /// The oracle-approximating intensity, the paper's Eq. 23 (not
    /// scikit-learn's form), toward `μ I` (`shrinkage_target = "identity"`).
    Oas,
    /// A given intensity, in `[0, 1]`, toward `μ I` (`target = None`), or
    /// toward `target`: a symmetric positive semidefinite matrix given as its
    /// lower triangle's rows, packed (entry `(i, j)`, `j ≤ i`, at
    /// `i(i + 1)/2 + j`), in the features' units.
    Fixed {
        intensity: f64,
        #[serde(default)]
        target: Option<Vec<f64>>,
    },
    /// Ledoit and Wolf's intensity on the correlation matrix, toward `diag(S)`
    /// (`shrinkage_target = "diagonal"`).
    LedoitWolfDiag,
    /// The oracle-approximating intensity, the paper's Eq. 23, on the
    /// correlation matrix, toward `diag(S)` (`shrinkage_target = "diagonal"`).
    OasDiag,
    /// A given intensity, in `[0, 1]`, toward `diag(S)`
    /// (`shrinkage_target = "diagonal"`).
    FixedDiag { intensity: f64 },
}

/// Which target [`shrink_into`] blends `c` toward.
#[derive(Debug, Clone, Copy)]
pub(crate) enum TargetKind<'a> {
    /// Spherical target `μ I`, `μ = tr(c) / k`.
    Identity,
    /// Diagonal target `diag(c)`: variances kept, off-diagonals scaled by `1 − s`.
    Diagonal,
    /// Custom symmetric PSD matrix in packed lower-triangle order.
    Matrix(&'a [f64]),
}

impl Shrinkage {
    /// Whether the intensity reads fourth moments (either [`Fourth`] for the
    /// identity target or [`DiagFourth`] for the diagonal target).
    pub fn needs_fourth(&self) -> bool {
        matches!(self, Self::LedoitWolf | Self::LedoitWolfDiag)
    }

    /// Whether the intensity reads [`Fourth`] (raw unstandardized fourth moments).
    pub fn needs_identity_fourth(&self) -> bool {
        matches!(self, Self::LedoitWolf)
    }

    /// Whether the intensity reads [`DiagFourth`] (per-feature fourth cross-moments).
    pub fn needs_diag_fourth(&self) -> bool {
        matches!(self, Self::LedoitWolfDiag)
    }

    /// Whether this shrinkage uses the diagonal target `diag(S)`.
    pub fn is_diagonal(&self) -> bool {
        matches!(
            self,
            Self::LedoitWolfDiag | Self::OasDiag | Self::FixedDiag { .. }
        )
    }

    /// The target kind [`shrink_into`] blends toward.
    pub(crate) fn target_kind(&self) -> TargetKind<'_> {
        match self {
            Self::LedoitWolf | Self::Oas | Self::Fixed { target: None, .. } => TargetKind::Identity,
            Self::Fixed {
                target: Some(t), ..
            } => TargetKind::Matrix(t.as_slice()),
            Self::LedoitWolfDiag | Self::OasDiag | Self::FixedDiag { .. } => TargetKind::Diagonal,
        }
    }

    /// The name a message gives it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::LedoitWolf | Self::LedoitWolfDiag => "ledoit_wolf",
            Self::Oas | Self::OasDiag => "oas",
            Self::Fixed { .. } | Self::FixedDiag { .. } => "fixed",
        }
    }

    /// Refuse an intensity outside `[0, 1]`, and a target not of `k`
    /// features, not finite, or not positive semidefinite. `model` names the
    /// model in the message.
    pub fn validate(&self, model: &str, k: usize) -> Result<(), String> {
        let (intensity, target) = match self {
            Self::Fixed { intensity, target } => (*intensity, target.as_deref()),
            Self::FixedDiag { intensity } => (*intensity, None),
            _ => return Ok(()),
        };
        if !(intensity.is_finite() && (0.0..=1.0).contains(&intensity)) {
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

/// `(1 − s) c + s T` into `dst`, both packed lower rows of `k × k`: `T` is
/// `μ I` (`μ = tr c / k`), `diag(c)` (leaving variances unchanged and scaling
/// off-diagonals by `1 − s`), or a given symmetric PSD matrix.
pub(crate) fn shrink_into(c: &[f64], k: usize, s: f64, target: TargetKind<'_>, dst: &mut [f64]) {
    debug_assert_eq!(c.len(), row_at(k));
    debug_assert_eq!(dst.len(), row_at(k));
    let keep = 1.0 - s;
    match target {
        TargetKind::Matrix(t) => {
            for ((d, &v), &tv) in dst.iter_mut().zip(c).zip(t) {
                *d = keep * v + s * tv;
            }
        }
        TargetKind::Identity => {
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
        TargetKind::Diagonal => {
            if s.is_nan() {
                dst.fill(f64::NAN);
                return;
            }
            for (d, &v) in dst.iter_mut().zip(c) {
                *d = keep * v;
            }
            for i in 0..k {
                let at = row_at(i) + i;
                dst[at] = c[at];
            }
        }
    }
}

/// Number of positive-variance features `q` and `‖R‖²_F` of the `q × q`
/// correlation submatrix of `c` (packed lower rows of `k × k`), avoiding
/// overflow/underflow by dividing off-diagonals by `√c_ii` and `√c_jj`
/// separately. Features with `c_ii ≤ 0` or non-finite variance are excluded.
pub(crate) fn corr_frobenius(c: &[f64], k: usize) -> (usize, f64) {
    let mut inv_stack = [0.0_f64; 64];
    let mut inv_heap = Vec::new();
    let inv: &mut [f64] = if k <= 64 {
        &mut inv_stack[..k]
    } else {
        inv_heap.resize(k, 0.0);
        &mut inv_heap
    };
    let mut q = 0usize;
    let mut all_fast = true;
    for (i, slot) in inv.iter_mut().enumerate() {
        let v = c[row_at(i) + i];
        if v.is_finite() && v > 0.0 {
            let r = 1.0 / v.sqrt();
            if r.is_finite() {
                *slot = r;
            } else {
                all_fast = false;
            }
            q += 1;
        } else {
            all_fast = false;
        }
    }
    if q <= 1 {
        return (q, q as f64);
    }
    if all_fast {
        let mut off = 0.0;
        for i in 1..k {
            let inv_i = inv[i];
            let at = row_at(i);
            let row = &c[at..at + i];
            let mut s = 0.0;
            for (&cij, &inv_j) in row.iter().zip(&inv[..i]) {
                let r = (cij * inv_i) * inv_j;
                s += r * r;
            }
            off += s;
        }
        return (q, q as f64 + 2.0 * off);
    }
    corr_frobenius_slow(c, k)
}

#[cold]
#[inline(never)]
fn corr_frobenius_slow(c: &[f64], k: usize) -> (usize, f64) {
    let mut sd = vec![0.0_f64; k];
    let mut q = 0usize;
    for (i, slot) in sd.iter_mut().enumerate() {
        let v = c[row_at(i) + i];
        if v.is_finite() && v > 0.0 {
            *slot = v.sqrt();
            q += 1;
        }
    }
    if q <= 1 {
        return (q, q as f64);
    }
    let mut off = 0.0;
    for i in 0..k {
        let sdi = sd[i];
        if sdi == 0.0 {
            continue;
        }
        let at = row_at(i);
        let row = &c[at..at + i];
        for (&cij, &sdj) in row.iter().zip(&sd[..i]) {
            if sdj > 0.0 {
                let r = (cij / sdi) / sdj;
                off += r * r;
            }
        }
    }
    (q, q as f64 + 2.0 * off)
}

/// Fused computation of `(q, ‖R‖²_F, F_Z)` for Ledoit-Wolf on the correlation
/// matrix: `q` active (positive-variance) features, `‖R‖²_F`, and the exact
/// standardized fourth moment `F_Z = Σ_{i,j active} E_w[z_i² z_j²] / (c_ii c_jj)`
/// from packed lower-triangle `m` with optional per-feature exponents `scales`
/// (empty when all 0).
pub(crate) fn corr_frob2_and_fourth(
    c: &[f64],
    m: &[f64],
    scales: &[i32],
    k: usize,
) -> (usize, f64, f64) {
    let mut inv_sd_stack = [0.0_f64; 64];
    let mut inv_vc_stack = [0.0_f64; 64];
    let mut inv_sd_heap = Vec::new();
    let mut inv_vc_heap = Vec::new();
    let (inv_sd, inv_vc): (&mut [f64], &mut [f64]) = if k <= 64 {
        (&mut inv_sd_stack[..k], &mut inv_vc_stack[..k])
    } else {
        inv_sd_heap.resize(k, 0.0);
        inv_vc_heap.resize(k, 0.0);
        (&mut inv_sd_heap, &mut inv_vc_heap)
    };
    let mut q = 0usize;
    let scaled = !scales.is_empty();
    let mut all_fast = true;
    for i in 0..k {
        let v = c[row_at(i) + i];
        if v.is_finite() && v > 0.0 {
            let isd = 1.0 / v.sqrt();
            let ivc = if scaled {
                let s = i64::from(scales[i]);
                if s == 0 {
                    isd * isd
                } else {
                    1.0 / crate::sqsum::ldexp(v, -2 * s)
                }
            } else {
                isd * isd
            };
            if isd.is_finite() && ivc.is_finite() {
                inv_sd[i] = isd;
                inv_vc[i] = ivc;
            } else {
                all_fast = false;
            }
            q += 1;
        } else {
            all_fast = false;
        }
    }
    if q <= 1 {
        return (q, q as f64, q as f64);
    }
    if all_fast {
        let mut off_r2 = 0.0;
        let mut diag_f = 0.0;
        let mut off_f = 0.0;
        for i in 0..k {
            let at = row_at(i);
            let isdi = inv_sd[i];
            let ivci = inv_vc[i];
            diag_f += (m[at + i] * ivci) * ivci;
            let crow = &c[at..at + i];
            let mrow = &m[at..at + i];
            let mut sr = 0.0;
            let mut sf = 0.0;
            for (((&cij, &mij), &isdj), &ivcj) in
                crow.iter().zip(mrow).zip(&inv_sd[..i]).zip(&inv_vc[..i])
            {
                let r = (cij * isdi) * isdj;
                sr += r * r;
                sf += (mij * ivci) * ivcj;
            }
            off_r2 += sr;
            off_f += sf;
        }
        return (q, q as f64 + 2.0 * off_r2, diag_f + 2.0 * off_f);
    }
    corr_frob2_and_fourth_slow(c, m, scales, k)
}

#[cold]
#[inline(never)]
fn corr_frob2_and_fourth_slow(c: &[f64], m: &[f64], scales: &[i32], k: usize) -> (usize, f64, f64) {
    let mut sd = vec![0.0_f64; k];
    let mut vc = vec![0.0_f64; k];
    let mut q = 0usize;
    let scaled = !scales.is_empty();
    for i in 0..k {
        let v = c[row_at(i) + i];
        if v.is_finite() && v > 0.0 {
            sd[i] = v.sqrt();
            vc[i] = if scaled {
                let s = i64::from(scales[i]);
                if s == 0 {
                    v
                } else {
                    crate::sqsum::ldexp(v, -2 * s)
                }
            } else {
                v
            };
            q += 1;
        }
    }
    if q <= 1 {
        return (q, q as f64, q as f64);
    }
    let mut off_r2 = 0.0;
    let mut diag_f = 0.0;
    let mut off_f = 0.0;
    for i in 0..k {
        let sdi = sd[i];
        if sdi == 0.0 {
            continue;
        }
        let vci = vc[i];
        let at = row_at(i);
        diag_f += (m[at + i] / vci) / vci;
        let crow = &c[at..at + i];
        let mrow = &m[at..at + i];
        for j in 0..i {
            let sdj = sd[j];
            if sdj > 0.0 {
                let r = (crow[j] / sdi) / sdj;
                off_r2 += r * r;
                off_f += (mrow[j] / vci) / vc[j];
            }
        }
    }
    (q, q as f64 + 2.0 * off_r2, diag_f + 2.0 * off_f)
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
/// `2^700`: the plain step's bound on `f` and `m_ii`.
const PLAIN_F: f64 = f64::from_bits((700 + 1023) << 52);
/// `2^-128`: lower plain bound on nonzero `|d_i|` for [`DiagFourth`].
const PLAIN_LO_D: f64 = f64::from_bits((1023 - 128) << 52);
/// `2^150`: upper plain bound on `|d_i|` for [`DiagFourth`].
const PLAIN_HI_D: f64 = f64::from_bits((1023 + 150) << 52);
/// `2^-256`: lower plain bound on nonzero `C_ii` for [`DiagFourth`].
const PLAIN_LO_SQ: f64 = f64::from_bits((1023 - 256) << 52);

/// The least `n` with `x ≤ 2^(limit + per n)`, `x`'s binary exponent read
/// by `frexp`, below 0 where `x` is under `2^limit`; where `x` is 0 or not
/// finite, one that bounds no scale.
pub(crate) fn steps_past(x: f64, limit: i64, per: i64) -> i64 {
    if !x.is_finite() || x <= 0.0 {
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

/// Per-feature third and fourth central cross-moments that Ledoit and Wolf's
/// intensity on the correlation matrix reads, kept in mean form beside the
/// co-moments: `M_ij = E_w[z̃_i² z̃_j²]` (packed lower triangle, `k(k + 1)/2`
/// numbers) and `T_ij = E_w[z̃_i z̃_j²]` (row-major `k × k`, `k²` numbers),
/// with `z̃_i = (x_i − m_i) · 2^(−s_i)` and optional per-feature exponents `s`
/// (empty when all 0). `4 k (3k + 1)` bytes, bounded by `O(k²)` like `C`.
///
/// Expanding `(z_i − u_i)² (z_j − u_j)²` and `(z_i − u_i)(z_j − u_j)²` about
/// the moved mean `m' = m + u` (`u = b d`, `a = λW / W'`, `b = w / W'`):
///
/// ```text
/// M'_ij = a (M_ij − 2 u_i T_ij − 2 u_j T_ji + u_i² C_jj + u_j² C_ii
///            + 4 u_i u_j C_ij + u_i² u_j²) + b (1 − b)⁴ d_i² d_j²
/// T'_ij = a (T_ij − 2 u_j C_ij − u_i C_jj − u_i u_j²) + b (1 − b)³ d_i d_j²
/// ```
///
/// The standardized fourth moment of `Z_i = z_i / √C_ii` is then exact at
/// every row (and pools linearly across classes under `ew_class` `"tied"`):
///
/// ```text
/// F_Z = E_w[‖Z‖⁴] = Σ_{i, j active} M_ij / (C̃_ii C̃_jj),   C̃_ii = C_ii · 4^(−s_i).
/// ```
#[inline]
fn strict_row_at(i: usize) -> usize {
    i.saturating_mul(i.saturating_sub(1)) / 2
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagFourth {
    pub(crate) m: Vec<f64>,
    /// Packed lower triangle of `E_w[z̃_i z̃_j²]` for `0 ≤ j ≤ i < k`.
    pub(crate) t_lo: Vec<f64>,
    /// Packed strict lower triangle of `E_w[z̃_j z̃_i²]` for `0 ≤ j < i < k`.
    pub(crate) t_up: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) s: Vec<i32>,
}

impl DiagFourth {
    pub fn new(k: usize) -> Self {
        Self {
            m: vec![0.0; row_at(k)],
            t_lo: vec![0.0; row_at(k)],
            t_up: vec![0.0; strict_row_at(k)],
            s: Vec::new(),
        }
    }

    /// Whether it is of `k` features, with valid per-feature exponents.
    pub fn has_shape(&self, k: usize) -> bool {
        self.m.len() == row_at(k)
            && self.t_lo.len() == row_at(k)
            && self.t_up.len() == strict_row_at(k)
            && (self.s.is_empty()
                || (self.s.len() == k && self.s.iter().all(|s| (-1200..=1200).contains(s))))
    }

    /// Packed lower triangle of `E_w[z̃_i² z̃_j²]`.
    pub fn m(&self) -> &[f64] {
        &self.m
    }

    /// Per-feature exponents `s` (empty when all 0).
    pub fn scales(&self) -> &[i32] {
        &self.s
    }

    #[inline]
    pub(crate) fn scale_of(&self, i: usize) -> i32 {
        self.s.get(i).copied().unwrap_or(0)
    }

    /// The row's step: `c` is the packed lower co-moments before the row,
    /// `d` the deviation before the row, `a` and `b` the mixing factors.
    /// `scratch` is reused across rows (`5k` floats) so no steady-state
    /// allocation occurs.
    pub(crate) fn learn(&mut self, c: &[f64], d: &[f64], a: f64, b: f64, scratch: &mut Vec<f64>) {
        if b == 0.0 && a == 1.0 {
            return;
        }
        if self.s.is_empty() && self.learn_plain(c, d, a, b, scratch) {
            return;
        }
        self.learn_scaled(c, d, a, b, scratch);
    }

    #[inline]
    fn learn_plain(
        &mut self,
        c: &[f64],
        d: &[f64],
        a: f64,
        b: f64,
        scratch: &mut Vec<f64>,
    ) -> bool {
        let k = d.len();
        for (i, &di) in d.iter().enumerate() {
            let ad = di.abs();
            let diag = row_at(i) + i;
            let cii = c[diag];
            let mii = self.m[diag];
            let d_ok = ad == 0.0 || (PLAIN_LO_D..=PLAIN_HI_D).contains(&ad);
            let c_ok = cii == 0.0 || (PLAIN_LO_SQ..=PLAIN_SQ).contains(&cii);
            let m_ok = mii.is_finite() && mii <= PLAIN_F;
            if !(d_ok && c_ok && m_ok) {
                return false;
            }
        }
        let nb = 1.0 - b;
        let nb2 = nb * nb;
        let b3 = b * nb2 * nb;
        let b4 = b * nb2 * nb2;
        // Pack `u`, `u2`, `d2`, `cdiag`, `b3d` into `scratch` (5k floats, zero allocs).
        scratch.clear();
        scratch.resize(5 * k, 0.0);
        let (u, rest) = scratch.split_at_mut(k);
        let (u2, rest) = rest.split_at_mut(k);
        let (d2, rest) = rest.split_at_mut(k);
        let (cdiag, b3d) = rest.split_at_mut(k);
        for i in 0..k {
            let di = d[i];
            let ui = b * di;
            u[i] = ui;
            u2[i] = ui * ui;
            d2[i] = di * di;
            cdiag[i] = c[row_at(i) + i];
            b3d[i] = b3 * di;
        }
        // Single fused contiguous pass over the lower triangle: every slice has
        // length `i` with disjoint writes to `m`, `t_lo`, and `t_up` so LLVM
        // vectorizes the inner loop with zero bounds checks or strided accesses.
        for i in 0..k {
            let at = row_at(i);
            let up = strict_row_at(i);
            let ui = u[i];
            let u2i = u2[i];
            let d2i = d2[i];
            let cii = cdiag[i];
            let row_b4 = b4 * d2i;
            let row_b3_i = b3d[i];
            let two_ui = 2.0 * ui;
            let four_ui = 4.0 * ui;
            let cii_plus_u2i = cii + u2i;
            let m_row = &mut self.m[at..at + i];
            let tl_row = &mut self.t_lo[at..at + i];
            let tu_row = &mut self.t_up[up..up + i];
            let c_row = &c[at..at + i];
            for j in 0..i {
                let cij = c_row[j];
                let uj = u[j];
                let u2j = u2[j];
                let d2j = d2[j];
                let cjj = cdiag[j];
                let tij = tl_row[j];
                let tji = tu_row[j];
                let mij = m_row[j];
                let cjj_plus_u2j = cjj + u2j;
                m_row[j] = a
                    * (mij - two_ui * tij - 2.0 * uj * tji
                        + u2i * cjj_plus_u2j
                        + u2j * cii
                        + four_ui * uj * cij)
                    + row_b4 * d2j;
                tl_row[j] = a * (tij - 2.0 * uj * cij - ui * cjj_plus_u2j) + row_b3_i * d2j;
                tu_row[j] = a * (tji - two_ui * cij - uj * cii_plus_u2i) + b3d[j] * d2i;
            }
            // Diagonal `j == i`.
            let tii = self.t_lo[at + i];
            let mii = self.m[at + i];
            self.m[at + i] =
                a * (mii - 4.0 * ui * tii + 6.0 * u2i * cii + u2i * u2i) + row_b4 * d2i;
            self.t_lo[at + i] = a * (tii - 3.0 * ui * cii - ui * u2i) + row_b3_i * d2i;
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn learn_scaled(&mut self, c: &[f64], d: &[f64], a: f64, b: f64, scratch: &mut Vec<f64>) {
        let k = d.len();
        if !(self.m.iter().all(|v| v.is_finite())
            && self.t_lo.iter().all(|v| v.is_finite())
            && self.t_up.iter().all(|v| v.is_finite()))
        {
            self.m.fill(0.0);
            self.t_lo.fill(0.0);
            self.t_up.fill(0.0);
            self.s.clear();
        }
        let mut held = vec![0i64; k];
        if self.s.len() == k {
            for (h, &s) in held.iter_mut().zip(&self.s) {
                *h = i64::from(s);
            }
        }
        let mut to = vec![0i64; k];
        for i in 0..k {
            let ad = d[i].abs();
            let diag = row_at(i) + i;
            let cii = c[diag];
            let mii = self.m[diag];
            let tii = self.t_lo[diag].abs();
            let lb = steps_past(ad, 128, 1)
                .max(steps_past(cii, 256, 2))
                .max(held[i] + steps_past(mii, 700, 4))
                .max(held[i] + steps_past(tii, 525, 3));
            let want_d = if ad > 0.0 && ad.is_finite() {
                steps_past(ad, 0, 1)
            } else {
                -100_000
            };
            let want_c = if cii > 0.0 && cii.is_finite() {
                steps_past(cii, 0, 2)
            } else {
                -100_000
            };
            let want = want_d.max(want_c);
            let target = if ad == 0.0 && cii == 0.0 && mii == 0.0 {
                0
            } else if lb > 0 {
                lb
            } else if want < -128 {
                want.max(lb)
            } else {
                0
            };
            to[i] = target.clamp(-1200, 1200);
        }
        if to != held {
            for i in 0..k {
                let at = row_at(i);
                let up = strict_row_at(i);
                let byi = to[i] - held[i];
                for j in 0..i {
                    let byj = to[j] - held[j];
                    self.m[at + j] = crate::sqsum::ldexp(self.m[at + j], -2 * (byi + byj));
                    self.t_lo[at + j] = crate::sqsum::ldexp(self.t_lo[at + j], -(byi + 2 * byj));
                    self.t_up[up + j] = crate::sqsum::ldexp(self.t_up[up + j], -(byj + 2 * byi));
                }
                self.m[at + i] = crate::sqsum::ldexp(self.m[at + i], -4 * byi);
                self.t_lo[at + i] = crate::sqsum::ldexp(self.t_lo[at + i], -3 * byi);
            }
        }
        if to.iter().all(|&v| v == 0) {
            self.s.clear();
        } else {
            self.s.resize(k, 0);
            for (dst, &src) in self.s.iter_mut().zip(&to) {
                *dst = src as i32;
            }
        }
        let nb = 1.0 - b;
        let nb2 = nb * nb;
        let b3 = b * nb2 * nb;
        let b4 = b * nb2 * nb2;
        scratch.clear();
        scratch.resize(5 * k, 0.0);
        let (u, rest) = scratch.split_at_mut(k);
        let (u2, rest) = rest.split_at_mut(k);
        let (d2, rest) = rest.split_at_mut(k);
        let (cdiag, b3d) = rest.split_at_mut(k);
        for i in 0..k {
            let di = crate::sqsum::ldexp(d[i], -to[i]);
            let ui = b * di;
            u[i] = ui;
            u2[i] = ui * ui;
            d2[i] = di * di;
            cdiag[i] = crate::sqsum::ldexp(c[row_at(i) + i], -2 * to[i]);
            b3d[i] = b3 * di;
        }
        for i in 0..k {
            let at = row_at(i);
            let up = strict_row_at(i);
            let ui = u[i];
            let u2i = u2[i];
            let d2i = d2[i];
            let cii = cdiag[i];
            let row_b4 = b4 * d2i;
            let row_b3_i = b3d[i];
            let toi = to[i];
            for j in 0..i {
                let cij = crate::sqsum::ldexp(c[at + j], -(toi + to[j]));
                let uj = u[j];
                let u2j = u2[j];
                let d2j = d2[j];
                let cjj = cdiag[j];
                let tij = self.t_lo[at + j];
                let tji = self.t_up[up + j];
                let mij = self.m[at + j];
                self.m[at + j] = a
                    * (mij - 2.0 * ui * tij - 2.0 * uj * tji
                        + u2i * cjj
                        + u2j * cii
                        + 4.0 * ui * uj * cij
                        + u2i * u2j)
                    + row_b4 * d2j;
                self.t_lo[at + j] =
                    a * (tij - 2.0 * uj * cij - ui * cjj - ui * u2j) + row_b3_i * d2j;
                self.t_up[up + j] = a * (tji - 2.0 * ui * cij - uj * cii - uj * u2i) + b3d[j] * d2i;
            }
            let tii = self.t_lo[at + i];
            let mii = self.m[at + i];
            self.m[at + i] =
                a * (mii - 4.0 * ui * tii + 6.0 * u2i * cii + u2i * u2i) + row_b4 * d2i;
            self.t_lo[at + i] = a * (tii - 3.0 * ui * cii - ui * u2i) + row_b3_i * d2i;
        }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) diag_fourth: Option<DiagFourth>,
}

impl ShrinkState {
    pub fn new(shrinkage: &Shrinkage, k: usize) -> Self {
        Self {
            fourth: shrinkage.needs_identity_fourth().then(|| Fourth::new(k)),
            kish: None,
            diag_fourth: shrinkage.needs_diag_fourth().then(|| DiagFourth::new(k)),
        }
    }

    /// Whether it holds what `shrinkage` reads, of `k` features (the fourth
    /// moments at a scale a row in the doubles takes them to).
    pub fn fits(&self, shrinkage: &Shrinkage, k: usize) -> bool {
        let fourth_ok = match &self.fourth {
            Some(f) => shrinkage.needs_identity_fourth() && f.has_shape(k),
            None => !shrinkage.needs_identity_fourth(),
        };
        let diag_ok = match &self.diag_fourth {
            Some(f) => shrinkage.needs_diag_fourth() && f.has_shape(k),
            None => !shrinkage.needs_diag_fourth(),
        };
        fourth_ok && diag_ok
    }

    /// Kish's size as of the last learned row.
    pub fn kish(&self) -> Option<f64> {
        self.kish
    }

    /// The raw fourth moments, under Ledoit and Wolf's intensity with the
    /// identity target.
    pub fn fourth(&self) -> Option<&Fourth> {
        self.fourth.as_ref()
    }

    /// The per-feature fourth cross-moments, under Ledoit and Wolf's intensity
    /// with the diagonal target.
    pub fn diag_fourth(&self) -> Option<&DiagFourth> {
        self.diag_fourth.as_ref()
    }

    /// Step whichever fourth-moment accumulator this state holds.
    pub(crate) fn learn(&mut self, c: &[f64], d: &[f64], a: f64, b: f64, scratch: &mut Vec<f64>) {
        if let Some(fourth) = self.fourth.as_mut() {
            fourth.learn(c, d, a, b, scratch);
        } else if let Some(diag) = self.diag_fourth.as_mut() {
            diag.learn(c, d, a, b, scratch);
        }
    }

    /// Whether this state carries any fourth-moment accumulator to step on
    /// each learned row.
    pub(crate) fn tracks_fourth(&self) -> bool {
        self.fourth.is_some() || self.diag_fourth.is_some()
    }
}

/// The intensity `shrinkage` gives the co-moments `c` (packed lower rows,
/// `k × k`), with Kish's size `n`, optional raw fourth moments `fourth`
/// (`(f, s)` for [`Shrinkage::LedoitWolf`]), and optional per-feature fourth
/// cross-moments `diag_m` (`(m, scales)` for [`Shrinkage::LedoitWolfDiag`]).
pub(crate) fn intensity(
    shrinkage: &Shrinkage,
    c: &[f64],
    k: usize,
    n: Option<f64>,
    fourth: Option<(f64, i32)>,
    diag_m: Option<(&[f64], &[i32])>,
) -> f64 {
    match shrinkage {
        Shrinkage::Fixed { intensity, .. } | Shrinkage::FixedDiag { intensity } => *intensity,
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
        Shrinkage::OasDiag => {
            if k <= 1 {
                return 0.0;
            }
            if !n.is_some_and(|v| v > 0.0 && v.is_finite()) {
                return f64::NAN;
            }
            let (q, frob2) = corr_frobenius(c, k);
            oas(q, q as f64, frob2, n)
        }
        Shrinkage::LedoitWolfDiag => {
            if k <= 1 {
                return 0.0;
            }
            if !n.is_some_and(|v| v > 0.0 && v.is_finite()) {
                return f64::NAN;
            }
            let Some((m, scales)) = diag_m else {
                return f64::NAN;
            };
            let (q, frob2, fourth_z) = corr_frob2_and_fourth(c, m, scales, k);
            ledoit_wolf(q, q as f64, frob2, fourth_z, n)
        }
    }
}

#[cfg(test)]
mod tests;
