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
//!   of `|x − m|⁴` over the rows ([`Fourth`]). Under `"diagonal"` (Schaefer &
//!   Strimmer 2005 Target D), the diagonal of `R` is identically 1 for every
//!   `s` and drops out of the quadratic loss, so only off-diagonal terms enter:
//!   `δ = (Σ_{i≠j} r_ij²) / q` and `β = (Σ_{i≠j} (E_w[z_i² z_j²] − r_ij²)) / (q n)`,
//!   computed from the off-diagonal entries of `R` and [`DiagFourth`].
//! - **OAS** (Chen, Wiesel, Eldar and Hero, IEEE Trans. Signal Processing 58,
//!   2010, Eq. 23, the limit of their iteration, Eqs. 21 and 22): `α =
//!   ‖S‖²_F / p²`, `s = min(((1 − 2/p) α + μ²) / ((n + 1 − 2/p)(α − μ² /
//!   p)), 1)`, 1 where the denominator is 0. Under `"diagonal"`, because the
//!   diagonal is unshrunk and has no variance in `R`, the matching Gaussian
//!   oracle fixed point on the off-diagonals is
//!   `s = min((q (q − 1) + Σ_{i≠j} r_ij²) / ((n + 1) Σ_{i≠j} r_ij²), 1)`.
//!   scikit-learn's `OAS` drops the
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

/// Ledoit-Wolf shrinkage intensity for the diagonal target `diag(S)`
/// (Schaefer & Strimmer 2005, Target D) from active feature count `q`,
/// off-diagonal squared correlation norm `off_frob2 = Σ_{i≠j} r_ij²`,
/// off-diagonal standardized fourth moment `off_fourth = Σ_{i≠j} E_w[z_i² z_j²]`,
/// and Kish's effective sample size `n`. Because `diag(S)` never shrinks the
/// diagonal, the diagonal's fourth-moment variance drops out of the quadratic
/// loss. Returns 0 when `q ≤ 1` or `off_frob2 ≤ 0` (already diagonal), and NaN
/// when `n` is not known.
pub fn ledoit_wolf_diag(q: usize, off_frob2: f64, off_fourth: f64, n: Option<f64>) -> f64 {
    if q <= 1 {
        return 0.0;
    }
    let Some(n) = n.filter(|n| *n > 0.0 && n.is_finite()) else {
        return f64::NAN;
    };
    let qf = q as f64;
    let delta = off_frob2 / qf;
    // Not above 0, a NaN included.
    if delta.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0.0;
    }
    let beta = ((off_fourth - off_frob2) / (qf * n)).max(0.0).min(delta);
    if beta == 0.0 { 0.0 } else { beta / delta }
}

/// Oracle-approximating shrinkage intensity for the diagonal target `diag(S)`
/// under Gaussian margins from active feature count `q`, off-diagonal squared
/// correlation norm `off_frob2 = Σ_{i≠j} r_ij²`, and Kish's effective sample
/// size `n`: `min((q (q − 1) + off_frob2) / ((n + 1) off_frob2), 1)`.
/// Returns 0 at `q ≤ 1`, 1 when `off_frob2 ≤ 0` (already diagonal), and NaN
/// when `n` is not known.
pub fn oas_diag(q: usize, off_frob2: f64, n: Option<f64>) -> f64 {
    if q <= 1 {
        return 0.0;
    }
    let Some(n) = n.filter(|n| *n > 0.0 && n.is_finite()) else {
        return f64::NAN;
    };
    let qf = q as f64;
    let num = qf * (qf - 1.0) + off_frob2;
    let den = (n + 1.0) * off_frob2;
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

/// Number of positive-variance features `q` and off-diagonal squared
/// correlation norm `Σ_{i≠j} r_ij²` of the `q × q` correlation submatrix of
/// `c` (packed lower rows of `k × k`), avoiding overflow/underflow by dividing
/// off-diagonals by `√c_ii` and `√c_jj` separately. Features with `c_ii ≤ 0`
/// or non-finite variance are excluded.
pub(crate) fn corr_off_frobenius(c: &[f64], k: usize) -> (usize, f64) {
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
        return (q, 0.0);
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
        return (q, 2.0 * off);
    }
    corr_off_frobenius_slow(c, k)
}

#[cold]
#[inline(never)]
fn corr_off_frobenius_slow(c: &[f64], k: usize) -> (usize, f64) {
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
        return (q, 0.0);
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
    (q, 2.0 * off)
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn aarch64_neon() -> Option<pulp::aarch64::Neon> {
    static NEON: std::sync::OnceLock<Option<pulp::aarch64::Neon>> = std::sync::OnceLock::new();
    *NEON.get_or_init(pulp::aarch64::Neon::try_new)
}

/// Dispatch a `pulp::WithSimd` kernel using 4-lane AVX2 on x86-64 when
/// available (matching [`crate::sgd::x86_v3`]), cached 2-lane NEON on aarch64,
/// and `pulp::Arch::new()` otherwise.
#[inline(always)]
pub(crate) fn dispatch_simd<W: pulp::WithSimd>(op: W) -> W::Output {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(simd) = crate::sgd::x86_v3() {
            return pulp::Simd::vectorize(simd, op);
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if let Some(simd) = aarch64_neon() {
            return pulp::Simd::vectorize(simd, op);
        }
    }
    pulp::Arch::new().dispatch(op)
}

/// Small 4-slot direct-mapped cache for scalar transcendental factors keyed by
/// exact `d_clock.to_bits()`. Covers constant-step streams and multi-step
/// clocks with a small alphabet of steps, eliminating repeated `exp2`/`pow`
/// calls to the exact bit using a branchless bitwise mask on the hit path so
/// multi-step streams suffer zero branch mispredictions. Never serialized
/// (`#[serde(skip)]`); four distinct quiet-NaN sentinels mark empty slots
/// (never equal to any finite `d_clock`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExpCache {
    keys: [u64; 4],
    vals: [u64; 4],
    next: u8,
}

impl Default for ExpCache {
    fn default() -> Self {
        Self {
            keys: [u64::MAX, u64::MAX - 1, u64::MAX - 2, u64::MAX - 3],
            vals: [0; 4],
            next: 0,
        }
    }
}

impl PartialEq for ExpCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl ExpCache {
    #[inline(always)]
    pub(crate) fn get_or(&mut self, d_clock: f64, f: impl FnOnce(f64) -> f64) -> f64 {
        let bits = d_clock.to_bits();
        let [k0, k1, k2, k3] = self.keys;
        let m0 = 0u64.wrapping_sub(u64::from(k0 == bits));
        let m1 = 0u64.wrapping_sub(u64::from(k1 == bits));
        let m2 = 0u64.wrapping_sub(u64::from(k2 == bits));
        let m3 = 0u64.wrapping_sub(u64::from(k3 == bits));
        if ((m0 | m1) | (m2 | m3)) != 0 {
            let [v0, v1, v2, v3] = self.vals;
            let out = ((v0 & m0) | (v1 & m1)) | ((v2 & m2) | (v3 & m3));
            return f64::from_bits(out);
        }
        self.insert(bits, d_clock, f)
    }

    #[cold]
    #[inline(never)]
    fn insert(&mut self, bits: u64, d_clock: f64, f: impl FnOnce(f64) -> f64) -> f64 {
        let v = f(d_clock);
        if d_clock.is_finite() {
            let idx = usize::from(self.next & 3);
            self.keys[idx] = bits;
            self.vals[idx] = v.to_bits();
            self.next = self.next.wrapping_add(1);
        }
        v
    }
}

/// SIMD setup of `sd = √v`, `inv_sd = 1 / sd`, `inv_vc = inv_sd²` followed by
/// the fused correlation Frobenius + fourth-moment pass for
/// [`corr_frob2_and_fourth_in`] in a single SIMD dispatch when all variances
/// are positive normal finite (`v >= f64::MIN_POSITIVE && v < inf`) and
/// unscaled. Every `isd` (`<= 2^511`) and `ivc` (`<= 2^1022`) is guaranteed
/// finite, and every lane executes IEEE-754 `sqrt`/`div`/`mul` in exact scalar
/// order.
struct CorrFrobFourthFastLanes<'a> {
    c: &'a [f64],
    m: &'a [f64],
    diag_v: &'a [f64],
    inv_sd: &'a mut [f64],
    inv_vc: &'a mut [f64],
    sd_out: Option<&'a mut [f64]>,
    k: usize,
}

impl pulp::WithSimd for CorrFrobFourthFastLanes<'_> {
    type Output = (f64, f64);

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let Self {
            c,
            m,
            diag_v,
            inv_sd,
            inv_vc,
            sd_out,
            k,
        } = self;
        assert!(diag_v.len() >= k && inv_sd.len() >= k && inv_vc.len() >= k);
        let (vv, vt) = S::as_simd_f64s(&diag_v[..k]);
        let (sv, st) = S::as_mut_simd_f64s(&mut inv_sd[..k]);
        let (cv, ct) = S::as_mut_simd_f64s(&mut inv_vc[..k]);
        let n = vv.len();
        let sv = &mut sv[..n];
        let cv = &mut cv[..n];
        let vone = simd.splat_f64s(1.0);
        if let Some(sd) = sd_out {
            assert!(sd.len() >= k);
            let (dv, dt) = S::as_mut_simd_f64s(&mut sd[..k]);
            let dv = &mut dv[..n];
            for idx in 0..n {
                let s = simd.sqrt_f64s(vv[idx]);
                dv[idx] = s;
                let isd = simd.div_f64s(vone, s);
                sv[idx] = isd;
                cv[idx] = simd.mul_f64s(isd, isd);
            }
            for idx in 0..vt.len() {
                let s = vt[idx].sqrt();
                dt[idx] = s;
                let isd = 1.0 / s;
                st[idx] = isd;
                ct[idx] = isd * isd;
            }
        } else {
            for idx in 0..n {
                let s = simd.sqrt_f64s(vv[idx]);
                let isd = simd.div_f64s(vone, s);
                sv[idx] = isd;
                cv[idx] = simd.mul_f64s(isd, isd);
            }
            for idx in 0..vt.len() {
                let s = vt[idx].sqrt();
                let isd = 1.0 / s;
                st[idx] = isd;
                ct[idx] = isd * isd;
            }
        }
        CorrFrobFourthLanes {
            c,
            m,
            inv_sd,
            inv_vc,
            k,
        }
        .with_simd(simd)
    }
}

// The rows each lane width of `CorrFrobFourthLanes` took, for the tests:
// four lanes, two, and the scalar loop read the same bits, so only a count
// tells a width that stopped being taken from one that runs.
#[cfg(test)]
thread_local! {
    static LANE_ROWS: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
}

// The calls of `corr_frob2_and_fourth_in` each path took, for the tests:
// the inline small-`k` pass, the fused SIMD one and the general one read the
// same bits on normal variances, so only a count tells them apart.
#[cfg(test)]
thread_local! {
    static PASSES: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
}

// The calls of `DiagFourth::learn_plain` that took the fused SIMD triangle
// and the inline scalar one, for the tests: both read the same bits.
#[cfg(test)]
thread_local! {
    static DIAG_PASSES: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
}

#[cfg(test)]
fn diag_pass(path: usize) {
    DIAG_PASSES.with(|c| {
        let mut n = c.get();
        n[path] += 1;
        c.set(n);
    });
}

#[cfg(test)]
fn pass_taken(path: usize) {
    PASSES.with(|c| {
        let mut n = c.get();
        n[path] += 1;
        c.set(n);
    });
}

#[cfg(test)]
fn lane_row(width: usize) {
    LANE_ROWS.with(|c| {
        let mut rows = c.get();
        rows[width] += 1;
        c.set(rows);
    });
}

/// SIMD inner pass of [`corr_frob2_and_fourth_in`]: strictly unfused
/// `mul_f64s` + exact lane-order summation so every result is bit-identical
/// to the scalar loop.
struct CorrFrobFourthLanes<'a> {
    c: &'a [f64],
    m: &'a [f64],
    inv_sd: &'a [f64],
    inv_vc: &'a [f64],
    k: usize,
}

impl pulp::WithSimd for CorrFrobFourthLanes<'_> {
    type Output = (f64, f64);

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let Self {
            c,
            m,
            inv_sd,
            inv_vc,
            k,
        } = self;
        let tri = row_at(k);
        assert!(c.len() >= tri && m.len() >= tri && inv_sd.len() >= k && inv_vc.len() >= k);
        let mut c_rem = &c[..tri];
        let mut m_rem = &m[..tri];
        let inv_sd = &inv_sd[..k];
        let inv_vc = &inv_vc[..k];
        let mut off_r2 = 0.0;
        let mut off_f = 0.0;
        for i in 0..k {
            let (crow_all, cr) = c_rem.split_at(i + 1);
            c_rem = cr;
            let (mrow_all, mr) = m_rem.split_at(i + 1);
            m_rem = mr;
            let isdi = inv_sd[i];
            let ivci = inv_vc[i];
            let crow = &crow_all[..i];
            let mrow = &mrow_all[..i];
            let srow = &inv_sd[..i];
            let vrow = &inv_vc[..i];
            let mut sr = 0.0;
            let mut sf = 0.0;
            let (cv, ct) = S::as_simd_f64s(crow);
            let (mv, mt) = S::as_simd_f64s(mrow);
            let (sv, st) = S::as_simd_f64s(srow);
            let (vv, vt) = S::as_simd_f64s(vrow);
            let n = cv.len();
            if n > 0 {
                let mv = &mv[..n];
                let sv = &sv[..n];
                let vv = &vv[..n];
                let visdi = simd.splat_f64s(isdi);
                let vivci = simd.splat_f64s(ivci);
                if S::F64_LANES == 4 {
                    #[cfg(test)]
                    {
                        lane_row(0);
                    }
                    for idx in 0..n {
                        let r = simd.mul_f64s(simd.mul_f64s(cv[idx], visdi), sv[idx]);
                        let r2 = simd.mul_f64s(r, r);
                        let mf = simd.mul_f64s(simd.mul_f64s(mv[idx], vivci), vv[idx]);
                        let mut rb = [0.0; 4];
                        let mut fb = [0.0; 4];
                        S::as_mut_simd_f64s(&mut rb).0[0] = r2;
                        S::as_mut_simd_f64s(&mut fb).0[0] = mf;
                        sr = (((sr + rb[0]) + rb[1]) + rb[2]) + rb[3];
                        sf = (((sf + fb[0]) + fb[1]) + fb[2]) + fb[3];
                    }
                } else if S::F64_LANES == 2 {
                    #[cfg(test)]
                    {
                        lane_row(1);
                    }
                    for idx in 0..n {
                        let r = simd.mul_f64s(simd.mul_f64s(cv[idx], visdi), sv[idx]);
                        let r2 = simd.mul_f64s(r, r);
                        let mf = simd.mul_f64s(simd.mul_f64s(mv[idx], vivci), vv[idx]);
                        let mut rb = [0.0; 2];
                        let mut fb = [0.0; 2];
                        S::as_mut_simd_f64s(&mut rb).0[0] = r2;
                        S::as_mut_simd_f64s(&mut fb).0[0] = mf;
                        sr = (sr + rb[0]) + rb[1];
                        sf = (sf + fb[0]) + fb[1];
                    }
                } else {
                    #[cfg(test)]
                    {
                        lane_row(2);
                    }
                    for (((&cij, &mij), &isdj), &ivcj) in crow.iter().zip(mrow).zip(srow).zip(vrow)
                    {
                        let r = (cij * isdi) * isdj;
                        sr += r * r;
                        sf += (mij * ivci) * ivcj;
                    }
                    off_r2 += sr;
                    off_f += sf;
                    continue;
                }
            }
            for (((&cij, &mij), &isdj), &ivcj) in ct.iter().zip(mt).zip(st).zip(vt) {
                let r = (cij * isdi) * isdj;
                sr += r * r;
                sf += (mij * ivci) * ivcj;
            }
            off_r2 += sr;
            off_f += sf;
        }
        (off_r2, off_f)
    }
}

/// Fused computation of `(q, Σ_{i≠j} r_ij², Σ_{i≠j} E_w[z_i² z_j²])` for
/// diagonal-target Ledoit-Wolf (Target D): `q` active (positive-variance)
/// features, off-diagonal squared correlation norm, and off-diagonal
/// standardized fourth moment from packed lower-triangle `m` with optional
/// per-feature exponents `scales` (empty when all 0).
pub(crate) fn corr_frob2_and_fourth(
    c: &[f64],
    m: &[f64],
    scales: &[i32],
    k: usize,
) -> (usize, f64, f64) {
    let mut scratch = Vec::new();
    let (q, off_frob2, off_fourth, _) =
        corr_frob2_and_fourth_in(c, m, scales, k, &mut scratch, None);
    (q, off_frob2, off_fourth)
}

/// [`corr_frob2_and_fourth`] using caller-provided `scratch` (`3k` floats,
/// reused across rows with zero stack zero-init or heap allocations), and
/// optionally writing `√c_ii` into `sd_out` when all features are on the fast
/// path (`returns (_, _, _, all_fast)` so `ew_cov` can skip recomputing `sqrt`
/// for `EwCovStat::Corr`, bit-identically).
pub(crate) fn corr_frob2_and_fourth_in(
    c: &[f64],
    m: &[f64],
    scales: &[i32],
    k: usize,
    scratch: &mut Vec<f64>,
    mut sd_out: Option<&mut Vec<f64>>,
) -> (usize, f64, f64, bool) {
    if scratch.len() < 3 * k {
        scratch.resize(3 * k, 0.0);
    }
    let (inv_sd, rest) = scratch.split_at_mut(k);
    let (inv_vc, rest) = rest.split_at_mut(k);
    let diag_v = &mut rest[..k];
    if let Some(sd) = sd_out.as_deref_mut()
        && sd.len() != k
    {
        sd.resize(k, 0.0);
    }
    if scales.is_empty() && k >= 2 {
        let mut all_normal_pos = true;
        let mut diag = 0usize;
        for (i, dst) in diag_v.iter_mut().enumerate() {
            let v = c[diag];
            diag += i + 2;
            *dst = v;
            all_normal_pos &= (f64::MIN_POSITIVE..f64::INFINITY).contains(&v);
        }
        if all_normal_pos {
            if k >= 8 {
                #[cfg(test)]
                {
                    pass_taken(1);
                }
                let (off_r2, off_f) = dispatch_simd(CorrFrobFourthFastLanes {
                    c,
                    m,
                    diag_v,
                    inv_sd,
                    inv_vc,
                    sd_out: sd_out.as_deref_mut().map(Vec::as_mut_slice),
                    k,
                });
                return (k, 2.0 * off_r2, 2.0 * off_f, true);
            }
            // Small `k` (2..=7): inline scalar avoids SIMD dispatch overhead.
            #[cfg(test)]
            {
                pass_taken(0);
            }
            if let Some(sd) = sd_out.as_deref_mut() {
                for i in 0..k {
                    let s = diag_v[i].sqrt();
                    sd[i] = s;
                    let isd = 1.0 / s;
                    inv_sd[i] = isd;
                    inv_vc[i] = isd * isd;
                }
            } else {
                for i in 0..k {
                    let isd = 1.0 / diag_v[i].sqrt();
                    inv_sd[i] = isd;
                    inv_vc[i] = isd * isd;
                }
            }
            let mut off_r2 = 0.0;
            let mut off_f = 0.0;
            let mut at = 0usize;
            for i in 0..k {
                let isdi = inv_sd[i];
                let ivci = inv_vc[i];
                let crow = &c[at..at + i];
                let mrow = &m[at..at + i];
                let mut sr = 0.0;
                let mut sf = 0.0;
                for j in 0..i {
                    let r = (crow[j] * isdi) * inv_sd[j];
                    sr += r * r;
                    sf += (mrow[j] * ivci) * inv_vc[j];
                }
                off_r2 += sr;
                off_f += sf;
                at += i + 1;
            }
            return (k, 2.0 * off_r2, 2.0 * off_f, true);
        }
    }
    #[cfg(test)]
    {
        pass_taken(2);
    }
    let mut q = 0usize;
    let scaled = !scales.is_empty();
    let mut all_fast = true;
    let mut diag = 0usize;
    for i in 0..k {
        let v = c[diag];
        diag += i + 2;
        if v.is_finite() && v > 0.0 {
            let sd_i = v.sqrt();
            if let Some(sd) = sd_out.as_deref_mut() {
                sd[i] = sd_i;
            }
            let isd = 1.0 / sd_i;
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
        return (q, 0.0, 0.0, false);
    }
    if all_fast {
        let (off_r2, off_f) = dispatch_simd(CorrFrobFourthLanes {
            c,
            m,
            inv_sd,
            inv_vc,
            k,
        });
        return (q, 2.0 * off_r2, 2.0 * off_f, true);
    }
    let (q, off_frob2, off_fourth) = corr_frob2_and_fourth_slow(c, m, scales, k);
    (q, off_frob2, off_fourth, false)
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
        return (q, 0.0, 0.0);
    }
    let mut off_r2 = 0.0;
    let mut off_f = 0.0;
    for i in 0..k {
        let sdi = sd[i];
        if sdi == 0.0 {
            continue;
        }
        let vci = vc[i];
        let at = row_at(i);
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
    (q, 2.0 * off_r2, 2.0 * off_f)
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
        let nb = 1.0 - b;
        let nb2 = nb * nb;
        let b3 = b * nb2 * nb;
        let b4 = b * nb2 * nb2;
        // Pack `u`, `u2`, `d2`, `c_u2`, `b3d` into `scratch` (5k floats, zero allocs)
        // in the same single `0..k` pass as the plain-range check (scratch has no side effects
        // on `self` if we return `false`).
        if scratch.len() < 5 * k {
            scratch.resize(5 * k, 0.0);
        }
        let (u, rest) = scratch.split_at_mut(k);
        let (u2, rest) = rest.split_at_mut(k);
        let (d2, rest) = rest.split_at_mut(k);
        let (c_u2, rest) = rest.split_at_mut(k);
        let b3d = &mut rest[..k];
        let mut diag = 0usize;
        for i in 0..k {
            let di = d[i];
            let ad = di.abs();
            let cii = c[diag];
            let mii = self.m[diag];
            diag += i + 2;
            let d_ok = ad == 0.0 || (PLAIN_LO_D..=PLAIN_HI_D).contains(&ad);
            let c_ok = cii == 0.0 || (PLAIN_LO_SQ..=PLAIN_SQ).contains(&cii);
            let m_ok = mii.is_finite() && mii <= PLAIN_F;
            if !(d_ok && c_ok && m_ok) {
                return false;
            }
            let ui = b * di;
            let u2i = ui * ui;
            u[i] = ui;
            u2[i] = u2i;
            d2[i] = di * di;
            c_u2[i] = cii + u2i;
            b3d[i] = b3 * di;
        }
        if k >= 6 {
            #[cfg(test)]
            {
                diag_pass(1);
            }
            dispatch_simd(DiagFourthLanes {
                m: &mut self.m,
                t_lo: &mut self.t_lo,
                t_up: &mut self.t_up,
                c,
                u,
                u2,
                d2,
                c_u2,
                b3d,
                a,
                b4,
                k,
            });
            return true;
        }
        // Small `k` (1..=5): inline scalar triangle avoids SIMD dispatch overhead.
        #[cfg(test)]
        {
            diag_pass(0);
        }
        let mut at = 0usize;
        let mut up = 0usize;
        for i in 0..k {
            let ui = u[i];
            let u2i = u2[i];
            let d2i = d2[i];
            let cii = c[at + i];
            let row_b4 = b4 * d2i;
            let row_b3_i = b3d[i];
            let two_ui = 2.0 * ui;
            let four_ui = 4.0 * ui;
            let cii_plus_u2i = c_u2[i];
            let m_row = &mut self.m[at..at + i];
            let tl_row = &mut self.t_lo[at..at + i];
            let tu_row = &mut self.t_up[up..up + i];
            let c_row = &c[at..at + i];
            for j in 0..i {
                let cij = c_row[j];
                let uj = u[j];
                let two_uj = 2.0 * uj;
                let u2j = u2[j];
                let d2j = d2[j];
                let cjj_u2j = c_u2[j];
                let tij = tl_row[j];
                let tji = tu_row[j];
                let mij = m_row[j];
                m_row[j] = a
                    * (mij - two_ui * tij - two_uj * tji
                        + u2i * cjj_u2j
                        + u2j * cii
                        + four_ui * uj * cij)
                    + row_b4 * d2j;
                tl_row[j] = a * (tij - two_uj * cij - ui * cjj_u2j) + row_b3_i * d2j;
                tu_row[j] = a * (tji - two_ui * cij - uj * cii_plus_u2i) + b3d[j] * d2i;
            }
            let tii = self.t_lo[at + i];
            let mii = self.m[at + i];
            self.m[at + i] =
                a * (mii - 4.0 * ui * tii + 6.0 * u2i * cii + u2i * u2i) + row_b4 * d2i;
            self.t_lo[at + i] = a * (tii - 3.0 * ui * cii - ui * u2i) + row_b3_i * d2i;
            at += i + 1;
            up += i;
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

/// SIMD-accelerated triangular update for [`DiagFourth::learn_plain`]:
/// strictly unfused `mul_f64s`/`add_f64s`/`sub_f64s` in exact scalar
/// association order, so every lane is bit-identical to the scalar loop.
struct DiagFourthLanes<'a> {
    m: &'a mut [f64],
    t_lo: &'a mut [f64],
    t_up: &'a mut [f64],
    c: &'a [f64],
    u: &'a [f64],
    u2: &'a [f64],
    d2: &'a [f64],
    c_u2: &'a [f64],
    b3d: &'a [f64],
    a: f64,
    b4: f64,
    k: usize,
}

impl pulp::WithSimd for DiagFourthLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let Self {
            m,
            t_lo,
            t_up,
            c,
            u,
            u2,
            d2,
            c_u2,
            b3d,
            a,
            b4,
            k,
        } = self;
        let tri = row_at(k);
        let strict = strict_row_at(k);
        assert!(
            m.len() >= tri
                && t_lo.len() >= tri
                && t_up.len() >= strict
                && c.len() >= tri
                && u.len() >= k
                && u2.len() >= k
                && d2.len() >= k
                && c_u2.len() >= k
                && b3d.len() >= k
        );
        let mut m_rem = &mut m[..tri];
        let mut tl_rem = &mut t_lo[..tri];
        let mut tu_rem = &mut t_up[..strict];
        let mut c_rem = &c[..tri];
        let u = &u[..k];
        let u2 = &u2[..k];
        let d2 = &d2[..k];
        let c_u2 = &c_u2[..k];
        let b3d = &b3d[..k];
        let va = simd.splat_f64s(a);
        for i in 0..k {
            let (m_all, mr) = std::mem::take(&mut m_rem).split_at_mut(i + 1);
            m_rem = mr;
            let (tl_all, tlr) = std::mem::take(&mut tl_rem).split_at_mut(i + 1);
            tl_rem = tlr;
            let (tu_row, tur) = std::mem::take(&mut tu_rem).split_at_mut(i);
            tu_rem = tur;
            let (c_all, cr) = c_rem.split_at(i + 1);
            c_rem = cr;

            let ui = u[i];
            let u2i = u2[i];
            let d2i = d2[i];
            let cii = c_all[i];
            let row_b4 = b4 * d2i;
            let row_b3_i = b3d[i];
            let two_ui = 2.0 * ui;
            let four_ui = 4.0 * ui;
            let cii_plus_u2i = c_u2[i];

            let (mv, mt) = S::as_mut_simd_f64s(&mut m_all[..i]);
            let (tlv, tlt) = S::as_mut_simd_f64s(&mut tl_all[..i]);
            let (tuv, tut) = S::as_mut_simd_f64s(tu_row);
            let (cv, ct) = S::as_simd_f64s(&c_all[..i]);
            let (uv, ut) = S::as_simd_f64s(&u[..i]);
            let (u2v, u2t) = S::as_simd_f64s(&u2[..i]);
            let (d2v, d2t) = S::as_simd_f64s(&d2[..i]);
            let (cu2v, cu2t) = S::as_simd_f64s(&c_u2[..i]);
            let (b3v, b3t) = S::as_simd_f64s(&b3d[..i]);

            let n = mv.len();
            if n > 0 {
                let tlv = &mut tlv[..n];
                let tuv = &mut tuv[..n];
                let cv = &cv[..n];
                let uv = &uv[..n];
                let u2v = &u2v[..n];
                let d2v = &d2v[..n];
                let cu2v = &cu2v[..n];
                let b3v = &b3v[..n];
                let vui = simd.splat_f64s(ui);
                let vu2i = simd.splat_f64s(u2i);
                let vd2i = simd.splat_f64s(d2i);
                let vcii = simd.splat_f64s(cii);
                let vrow_b4 = simd.splat_f64s(row_b4);
                let vrow_b3_i = simd.splat_f64s(row_b3_i);
                let vtwo_ui = simd.splat_f64s(two_ui);
                let vfour_ui = simd.splat_f64s(four_ui);
                let vcii_u2i = simd.splat_f64s(cii_plus_u2i);
                for j in 0..n {
                    let cij = cv[j];
                    let uj = uv[j];
                    let two_uj = simd.add_f64s(uj, uj);
                    let u2j = u2v[j];
                    let d2j = d2v[j];
                    let cjj_u2j = cu2v[j];
                    let tij = tlv[j];
                    let tji = tuv[j];
                    let mij = mv[j];

                    // m_row[j] = a * ((((mij - two_ui*tij) - two_uj*tji) + u2i*cjj_u2j)
                    //                 + u2j*cii + (four_ui*uj)*cij) + row_b4*d2j
                    let acc = simd.sub_f64s(mij, simd.mul_f64s(vtwo_ui, tij));
                    let acc = simd.sub_f64s(acc, simd.mul_f64s(two_uj, tji));
                    let acc = simd.add_f64s(acc, simd.mul_f64s(vu2i, cjj_u2j));
                    let acc = simd.add_f64s(acc, simd.mul_f64s(u2j, vcii));
                    let acc = simd.add_f64s(acc, simd.mul_f64s(simd.mul_f64s(vfour_ui, uj), cij));
                    mv[j] = simd.add_f64s(simd.mul_f64s(va, acc), simd.mul_f64s(vrow_b4, d2j));

                    // tl_row[j] = a * ((tij - two_uj*cij) - ui*cjj_u2j) + row_b3_i*d2j
                    let tl_acc = simd.sub_f64s(tij, simd.mul_f64s(two_uj, cij));
                    let tl_acc = simd.sub_f64s(tl_acc, simd.mul_f64s(vui, cjj_u2j));
                    tlv[j] =
                        simd.add_f64s(simd.mul_f64s(va, tl_acc), simd.mul_f64s(vrow_b3_i, d2j));

                    // tu_row[j] = a * ((tji - two_ui*cij) - uj*cii_u2i) + b3d[j]*d2i
                    let tu_acc = simd.sub_f64s(tji, simd.mul_f64s(vtwo_ui, cij));
                    let tu_acc = simd.sub_f64s(tu_acc, simd.mul_f64s(uj, vcii_u2i));
                    tuv[j] = simd.add_f64s(simd.mul_f64s(va, tu_acc), simd.mul_f64s(b3v[j], vd2i));
                }
            }
            let nt = mt.len();
            if nt > 0 {
                let tlt = &mut tlt[..nt];
                let tut = &mut tut[..nt];
                let ct = &ct[..nt];
                let ut = &ut[..nt];
                let u2t = &u2t[..nt];
                let d2t = &d2t[..nt];
                let cu2t = &cu2t[..nt];
                let b3t = &b3t[..nt];
                for j in 0..nt {
                    let cij = ct[j];
                    let uj = ut[j];
                    let two_uj = 2.0 * uj;
                    let u2j = u2t[j];
                    let d2j = d2t[j];
                    let cjj_u2j = cu2t[j];
                    let tij = tlt[j];
                    let tji = tut[j];
                    let mij = mt[j];
                    mt[j] = a
                        * (mij - two_ui * tij - two_uj * tji
                            + u2i * cjj_u2j
                            + u2j * cii
                            + four_ui * uj * cij)
                        + row_b4 * d2j;
                    tlt[j] = a * (tij - two_uj * cij - ui * cjj_u2j) + row_b3_i * d2j;
                    tut[j] = a * (tji - two_ui * cij - uj * cii_plus_u2i) + b3t[j] * d2i;
                }
            }
            // Diagonal `j == i`.
            let tii = tl_all[i];
            let mii = m_all[i];
            m_all[i] = a * (mii - 4.0 * ui * tii + 6.0 * u2i * cii + u2i * u2i) + row_b4 * d2i;
            tl_all[i] = a * (tii - 3.0 * ui * cii - ui * u2i) + row_b3_i * d2i;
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
            let (q, off_frob2) = corr_off_frobenius(c, k);
            oas_diag(q, off_frob2, n)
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
            let (q, off_frob2, off_fourth) = corr_frob2_and_fourth(c, m, scales, k);
            ledoit_wolf_diag(q, off_frob2, off_fourth, n)
        }
    }
}

/// Like [`intensity`], reusing caller `scratch` (`2k` floats) and optionally
/// populating `sd_out` with `√c_ii` when `shrinkage` is `LedoitWolfDiag` and
/// every feature took the fast path (returned as `(intensity, sd_ready)`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn intensity_in(
    shrinkage: &Shrinkage,
    c: &[f64],
    k: usize,
    n: Option<f64>,
    fourth: Option<(f64, i32)>,
    diag_m: Option<(&[f64], &[i32])>,
    scratch: &mut Vec<f64>,
    sd_out: Option<&mut Vec<f64>>,
) -> (f64, bool) {
    if let Shrinkage::LedoitWolfDiag = shrinkage {
        if k <= 1 {
            return (0.0, false);
        }
        if !n.is_some_and(|v| v > 0.0 && v.is_finite()) {
            return (f64::NAN, false);
        }
        let Some((m, scales)) = diag_m else {
            return (f64::NAN, false);
        };
        let (q, off_frob2, off_fourth, sd_ready) =
            corr_frob2_and_fourth_in(c, m, scales, k, scratch, sd_out);
        return (ledoit_wolf_diag(q, off_frob2, off_fourth, n), sd_ready);
    }
    (intensity(shrinkage, c, k, n, fourth, diag_m), false)
}

#[cfg(test)]
mod tests;
